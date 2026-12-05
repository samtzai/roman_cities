"""
Elliptical conformal regions (``EllipseUncertainty``) next to the conformal circles.

The circles of ``src/uncertainty.py`` use the distance error as non-conformity score, so every
direction is treated alike. Here the score is the Mahalanobis distance of the residual vector
``r = (east, north)`` in km (true site minus prediction, local metric frame at the prediction):

    s(r) = sqrt(r' Sigma^-1 r) / scale      ->   region  r' Sigma^-1 r <= (q * scale)^2

* ``Sigma`` is the second-moment matrix of the training places' out-of-fold residual vectors
  (the same inner K-fold errors as the circles), in three variants: ``global``, ``province``
  (one per province, shrunk towards the global one with weight ``kappa``) and ``local`` (the
  ``k_local`` nearest training places, shrunk the same way);
* ``scale`` is the difficulty scale of the circles (``adaptive``), or 1 (``adaptive=False``);
* ``q`` is the finite-sample conformal quantile of the calibration scores, the same formula as
  the circles (``conformal_quantile``).

No leakage: the ``Sigma`` of a calibration place j is estimated **without j** (leave-one-out
over the training residuals), and the ``Sigma`` of a new place only uses training places.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from src.metrics import EARTH_RADIUS_KM
from src.uncertainty import conformal_quantile

VARIANTS = ("global", "province", "local")
_COS0 = np.cos(np.radians(40.0))
_EPS = 1e-6


# ----------------------------------------------------------------------------- geometry
def residual_km(true_lat, true_lon, pred_lat, pred_lon) -> np.ndarray:
    """(n, 2) east / north vector in km from the prediction to the true site (local frame)."""
    tl, tn, pl, pn = (np.asarray(v, float) for v in (true_lat, true_lon, pred_lat, pred_lon))
    east = EARTH_RADIUS_KM * np.cos(np.radians(pl)) * np.radians(tn - pn)
    north = EARTH_RADIUS_KM * np.radians(tl - pl)
    return np.column_stack([east, north])


def offset_to_latlon(lat, lon, east_km, north_km) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of ``residual_km``: point at (east, north) km from (lat, lon), local frame."""
    lat = np.asarray(lat, float)
    out_lat = lat + np.degrees(np.asarray(north_km, float) / EARTH_RADIUS_KM)
    out_lon = np.asarray(lon, float) + np.degrees(
        np.asarray(east_km, float) / (EARTH_RADIUS_KM * np.cos(np.radians(lat)))
    )
    return out_lat, out_lon


def plane_km(lat, lon) -> np.ndarray:
    """(n, 2) rough planar km (only used to find neighbours; same formula in the calculator)."""
    return EARTH_RADIUS_KM * np.radians(
        np.column_stack([np.asarray(lon, float) * _COS0, np.asarray(lat, float)])
    )


# ----------------------------------------------------------------------------- covariances
# A symmetric 2x2 matrix is stored as three numbers (xx, xy, yy), one row per place.
def outer(res: np.ndarray) -> np.ndarray:
    """(n, 3) ``(e*e, e*n, n*n)`` of residual vectors."""
    res = np.asarray(res, float)
    return np.column_stack([res[:, 0] ** 2, res[:, 0] * res[:, 1], res[:, 1] ** 2])


def mahalanobis_sq(res: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """``r' Sigma^-1 r`` for residuals ``(n, 2)`` and matrices ``(n, 3)`` (or one ``(3,)``)."""
    res, sigma = np.asarray(res, float), np.atleast_2d(np.asarray(sigma, float))
    a, b, c = sigma[:, 0], sigma[:, 1], sigma[:, 2]
    det = np.maximum(a * c - b * b, _EPS)
    e, n = res[:, 0], res[:, 1]
    return (c * e * e - 2 * b * e * n + a * n * n) / det


def ellipse_axes(sigma: np.ndarray, t: np.ndarray | float = 1.0):
    """
    Semi-axes and orientation of ``r' Sigma^-1 r <= t^2``.

    Returns ``(major, minor, angle_deg)``; the angle is the azimuth of the major axis, in degrees
    clockwise from north, in [0, 180).
    """
    sigma = np.atleast_2d(np.asarray(sigma, float))
    a, b, c = sigma[:, 0], sigma[:, 1], sigma[:, 2]
    half, rad = (a + c) / 2, np.sqrt(((a - c) / 2) ** 2 + b * b)
    lam1, lam2 = half + rad, np.maximum(half - rad, 0.0)
    theta = 0.5 * np.arctan2(2 * b, a - c)  # from east, counter-clockwise
    az = np.degrees(np.pi / 2 - theta) % 180.0
    t = np.asarray(t, float)
    return t * np.sqrt(lam1), t * np.sqrt(lam2), az


def shrink(group: np.ndarray, n_group: np.ndarray, glob: np.ndarray, kappa: float) -> np.ndarray:
    """``(n S_group + kappa S_global) / (n + kappa)``; with no place it is the global matrix."""
    w = np.asarray(n_group, float)[:, None]
    return (w * group + kappa * glob) / (w + kappa)


class EllipseUncertainty:
    """Conformal ellipse of a prediction: fitted on training residual vectors (see module doc)."""

    def __init__(
        self,
        variant: str = "province",
        levels: Iterable[float] = (0.8, 0.9),
        adaptive: bool = True,
        kappa: float = 10.0,
        k_local: int = 25,
    ) -> None:
        if variant not in VARIANTS:
            raise ValueError(f"unknown ellipse variant {variant!r}")
        self.variant, self.levels = variant, tuple(float(lv) for lv in levels)
        self.adaptive, self.kappa, self.k_local = bool(adaptive), float(kappa), int(k_local)

    # -- fitting
    def fit(
        self,
        pos: np.ndarray,
        province: np.ndarray,
        resid: np.ndarray,
        scale: np.ndarray | None = None,
    ) -> EllipseUncertainty:
        """``pos``: (n, 2) planar km of the training places (``plane_km``); ``resid``: (n, 2)."""
        n = len(resid)
        self.pos_ = np.asarray(pos, float)
        self.prov_ = np.asarray(province).astype(str)
        self.resid_ = np.asarray(resid, float)
        self.outer_ = outer(self.resid_)
        self.sum_ = self.outer_.sum(axis=0)
        self.sigma_global_ = self.sum_ / n
        self.provinces_ = sorted(set(self.prov_))
        self.prov_sum_ = {p: self.outer_[self.prov_ == p].sum(axis=0) for p in self.provinces_}
        self.prov_n_ = {p: int((self.prov_ == p).sum()) for p in self.provinces_}
        self.scale_ = np.ones(n) if scale is None or not self.adaptive else np.asarray(scale, float)
        # calibration: every place scored with a Sigma estimated without itself
        sig = self._sigma_loo()
        d = np.sqrt(mahalanobis_sq(self.resid_, sig)) / self.scale_
        self.cal_scores_ = np.sort(d)
        self.q_ = {lv: conformal_quantile(self.cal_scores_, lv) for lv in self.levels}
        return self

    def _sigma_loo(self) -> np.ndarray:
        n = len(self.resid_)
        glob = (self.sum_ - self.outer_) / (n - 1)
        if self.variant == "global":
            return glob
        if self.variant == "province":
            gs = np.stack([self.prov_sum_[p] for p in self.prov_])
            gn = np.array([self.prov_n_[p] for p in self.prov_]) - 1
            grp = np.where(gn[:, None] > 0, (gs - self.outer_) / np.maximum(gn, 1)[:, None], glob)
            return shrink(grp, gn, glob, self.kappa)
        k = min(self.k_local, n - 1)
        _, idx = cKDTree(self.pos_).query(self.pos_, k=k + 1)
        idx = idx[:, 1:]  # drop the place itself
        return shrink(self.outer_[idx].mean(axis=1), np.full(n, k), glob, self.kappa)

    # -- prediction
    def sigma(self, pos: np.ndarray, province: np.ndarray) -> np.ndarray:
        """(m, 3) matrix for new places (training places only)."""
        m = len(pos)
        glob = np.tile(self.sigma_global_, (m, 1))
        if self.variant == "global":
            return glob
        if self.variant == "province":
            prov = np.asarray(province).astype(str)
            gn = np.array([self.prov_n_.get(p, 0) for p in prov])
            gs = np.stack([self.prov_sum_.get(p, np.zeros(3)) for p in prov])
            grp = np.where(gn[:, None] > 0, gs / np.maximum(gn, 1)[:, None], glob)
            return shrink(grp, gn, glob, self.kappa)
        k = min(self.k_local, len(self.pos_))
        _, idx = cKDTree(self.pos_).query(np.asarray(pos, float), k=k)
        idx = idx.reshape(m, k)
        return shrink(self.outer_[idx].mean(axis=1), np.full(m, k), glob, self.kappa)

    def predict(self, pos: np.ndarray, province: np.ndarray, scale: np.ndarray | None = None):
        """Per place: ``sigma`` (m, 3) and, per level, the threshold ``t = q * scale`` (km)."""
        s = np.ones(len(pos)) if scale is None or not self.adaptive else np.asarray(scale, float)
        out: dict[str, Any] = {"sigma": self.sigma(pos, province)}
        for lv in self.levels:
            out[f"t_{int(round(100 * lv))}"] = self.q_[lv] * s
        return out

    def score(self, res: np.ndarray, sigma: np.ndarray, scale: np.ndarray | None = None):
        """Mahalanobis score of residual vectors (divided by the scale when adaptive)."""
        d = np.sqrt(mahalanobis_sq(res, sigma))
        return d / (np.ones(len(d)) if scale is None or not self.adaptive else scale)


def ellipse_area(sigma: np.ndarray, t: np.ndarray | float) -> np.ndarray:
    """Area (km2) of ``r' Sigma^-1 r <= t^2``: ``pi t^2 sqrt(det Sigma)``."""
    sigma = np.atleast_2d(np.asarray(sigma, float))
    det = np.maximum(sigma[:, 0] * sigma[:, 2] - sigma[:, 1] ** 2, 0.0)
    return np.pi * np.asarray(t, float) ** 2 * np.sqrt(det)
