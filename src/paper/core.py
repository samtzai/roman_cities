"""
Shared pieces of the paper stages: polynomial maps of order 1-3, east/north residuals in km,
cross-validated predictions and a few small statistics helpers.

The polynomial terms are those of ``sklearn.preprocessing.PolynomialFeatures`` on the centred
Ptolemaic coordinates ``x = lon - 10``, ``y = lat - 40`` (order 1: ``1, x, y``; order 2 adds
``x², xy, y²``; order 3 adds ``x³, x²y, xy², y³``), fitted by ordinary least squares, one
equation per modern coordinate. ``PolyMap(1)`` is the same map as ``src.model.LinearMap``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.metrics import haversine_km

LON0, LAT0 = 10.0, 40.0  # centring of Ptolemy's coordinates (as src.model.CENTER)
KM_LAT = 110.57  # km per degree of latitude
KM_LON_EQ = 111.32  # km per degree of longitude at the equator


def poly_terms(lon, lat, degree: int) -> np.ndarray:
    """``(n, p)`` design of the centred Ptolemaic coordinates up to ``degree``."""
    x = np.asarray(lon, float) - LON0
    y = np.asarray(lat, float) - LAT0
    cols = [np.ones_like(x)]
    for d in range(1, degree + 1):
        for j in range(d + 1):  # x^(d-j) y^j, the PolynomialFeatures order
            cols.append(x ** (d - j) * y**j)
    return np.column_stack(cols)


def term_names(degree: int) -> list[str]:
    names = ["1"]
    for d in range(1, degree + 1):
        for j in range(d + 1):
            px, py = d - j, j
            t = ("x" + (f"^{px}" if px > 1 else "")) * (px > 0) + (
                "y" + (f"^{py}" if py > 1 else "")
            ) * (py > 0)
            names.append(t)
    return names


def n_terms(degree: int) -> int:
    return (degree + 1) * (degree + 2) // 2


class PolyMap:
    """Polynomial map of order ``degree`` from Ptolemy's (lon, lat) to modern (lat, lon)."""

    kind = "poly"

    def __init__(self, degree: int = 1) -> None:
        if degree not in (1, 2, 3):
            raise ValueError("degree must be 1, 2 or 3")
        self.degree = int(degree)
        self.coef_: np.ndarray | None = None  # (p, 2): columns lat, lon

    def design(self, df: pd.DataFrame) -> np.ndarray:
        return poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, self.degree)

    def fit(self, df: pd.DataFrame) -> PolyMap:
        y = df[["Modern_Lat", "Modern_Lon"]].to_numpy(float)
        self.coef_ = np.linalg.lstsq(self.design(df), y, rcond=None)[0]
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("fit must be called before predict")
        return self.design(df) @ self.coef_

    def predict_lonlat(self, lon, lat) -> np.ndarray:
        """``(n, 2)`` modern (lat, lon) of Ptolemaic (lon, lat) arrays."""
        return poly_terms(lon, lat, self.degree) @ self.coef_

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "degree": self.degree, "coef": self.coef_.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> PolyMap:
        m = cls(d["degree"])
        m.coef_ = np.asarray(d["coef"], float)
        return m


def east_north_km(dlat, dlon, lat) -> np.ndarray:
    """``(n, 2)`` (east, north) km of a (dlat, dlon) degree offset at latitude ``lat``."""
    dlat, dlon, lat = (np.asarray(v, float) for v in (dlat, dlon, lat))
    return np.column_stack([dlon * KM_LON_EQ * np.cos(np.radians(lat)), dlat * KM_LAT])


def offset_lonlat(lat, lon, east_km, north_km) -> tuple[np.ndarray, np.ndarray]:
    """(lat, lon) of a point displaced by (east, north) km (inverse of ``east_north_km``)."""
    lat = np.asarray(lat, float)
    return (
        lat + np.asarray(north_km, float) / KM_LAT,
        np.asarray(lon, float) + np.asarray(east_km, float) / (KM_LON_EQ * np.cos(np.radians(lat))),
    )


def residuals_en(df: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    """(east, north) km of the true site minus the prediction, at the true latitude."""
    y = df[["Modern_Lat", "Modern_Lon"]].to_numpy(float)
    return east_north_km(y[:, 0] - pred[:, 0], y[:, 1] - pred[:, 1], y[:, 0])


def error_km(df: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    return haversine_km(pred[:, 0], pred[:, 1], df.Modern_Lat.to_numpy(), df.Modern_Lon.to_numpy())


def cv_predict(df: pd.DataFrame, degree: int, folds: Sequence[np.ndarray]) -> np.ndarray:
    """Out-of-fold (lat, lon) predictions: every fold's test indices predicted from the rest."""
    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, degree)
    y = df[["Modern_Lat", "Modern_Lon"]].to_numpy(float)
    out = np.full((len(df), 2), np.nan)
    idx = np.arange(len(df))
    for te in folds:
        te = np.asarray(te, int)
        tr = np.setdiff1d(idx, te)
        b = np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
        out[te] = xd[te] @ b
    return out


def loo_folds(n: int) -> list[np.ndarray]:
    return [np.array([i]) for i in range(n)]


def holm(p: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaN kept)."""
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    order = np.argsort(q)
    m = len(q)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * q[i])
        adj[i] = min(1.0, run)
    out[ok] = adj
    return out


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson 95 % interval of a proportion ``k / n``."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(c - h), float(c + h)


def gaussian_coverage(k: float) -> float:
    """Coverage of the k-sigma ellipse of a bivariate normal: 1 - exp(-k²/2)."""
    return float(1.0 - np.exp(-0.5 * k * k))


def ellipse_axes(cov: np.ndarray) -> tuple[float, float, float]:
    """(major, minor) 1-sigma semi-axes and the major-axis azimuth (deg from north, 0-180)."""
    w, v = np.linalg.eigh(np.asarray(cov, float))
    a, b = float(np.sqrt(max(w[1], 0))), float(np.sqrt(max(w[0], 0)))
    az = float(np.degrees(np.arctan2(v[0, 1], v[1, 1])) % 180)  # (east, north) frame
    return a, b, az


def mahalanobis(r: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Mahalanobis length of each row of ``r`` under ``cov``."""
    r = np.atleast_2d(r)
    return np.sqrt(np.einsum("ij,jk,ik->i", r, np.linalg.inv(cov), r))


def conformal_quantile(scores: np.ndarray, level: float) -> float:
    """Split-conformal quantile: the ceil((m + 1) level)-th smallest of ``m`` scores."""
    s = np.sort(np.asarray(scores, float))
    m = len(s)
    k = int(np.ceil((m + 1) * level))
    return float(s[min(k, m) - 1])
