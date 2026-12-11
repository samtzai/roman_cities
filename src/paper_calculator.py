"""
The paper method in the online calculator (stages ``export_paper_calculator`` and
``empire_export_paper_calculator``).

The paper (Romera, J.M., Álvarez, I., Picón, A., 2026, "Assessing the positional uncertainty of
Ptolemy's Hispania: calibrated error ellipses", arXiv:2612.16494,
https://doi.org/10.48550/arXiv.2612.16494; 98
curated cities of Hispania) recommends one procedure: the order-1 affine map of Ptolemy's
coordinates, the zone-wise covariance Σ of its residuals (the residual vectors of the 25 places
whose leave-one-out predictions are nearest, shrunk towards the global Σ with weight ``kappa``),
the 68 % and 95 % conformal regions (radii ``q68`` and ``q95`` in σ units, the conformal quantiles
of the leave-one-out scores) and, for a candidate site, the score ``P = exp(-d²/2)`` of its
Mahalanobis distance ``d``. This module fits that procedure (and the orders 2 and 3 as a
comparison, and the GLS + kriging correction of the order-1 residuals) on any set of known places
with the code of ``src/paper`` re-written for a generic projection and leave-one-group-out:

* ``h98``  - the 98 cities: exactly the paper's fit; its headline numbers are taken from the
  paper outputs and checked against the refit (``--paper-dir``);
* ``h241`` - the same method on the 241 places of Hispania (evaluated in the paper, section
  "Extension to 241 places", against a less certain reference);
* the 13 regions of the Roman Empire (``--empire``), one fit per region, leave-one-site-out.

Distances between places are measured in ETRS89/UTM 30N km in Hispania and in the region's
Lambert azimuthal equal-area frame elsewhere (as the rest of the calculator). ``PaperModel`` is
the Python mirror of ``PaperModel`` in ``calculator/calc.js``; ``tests/test_paper_calculator.py``
checks both against each other and against the paper.

    python3 -m src.paper_calculator --data98 outputs/paper/data/places98.csv \\
        --data241 outputs/data/places.csv --paper-dir outputs/paper --bundle calculator \\
        --output calculator/paper_models.json --metrics outputs/calculator/paper/metrics.json
    python3 -m src.paper_calculator --empire --data outputs/empire/data/places.csv \\
        --regions outputs/empire/data/regions.csv --bundle calculator/empire \\
        --output calculator/empire/paper_models.json \\
        --metrics outputs/empire/calculator/paper/metrics.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.paper.core import (
    conformal_quantile,
    east_north_km,
    ellipse_axes,
    poly_terms,
)

Y_COLS = ["Modern_Lat", "Modern_Lon"]
LONS, LATS = np.arange(2, 22), np.arange(35, 47)  # Ptolemy's graticule of Hispania (paper)
SITE_TYPES = ("city", "port")
KRIGING_DUP_KM = 1.0  # sites closer than this count as one modern site
KRIGING_DUP_NUGGET = 0.01  # minimum nugget share of the sill when there are such sites
EARTH_R = 6371.0


# ----------------------------------------------------------------------------- frames
def frame_km(frame: dict[str, Any], lat, lon) -> np.ndarray:
    """``(n, 2)`` km of (lat, lon): UTM 30N (``utm30``) or the region's LAEA (``laea``)."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    if frame["kind"] == "utm30":
        from src.calculator import to_km

        return np.asarray(to_km(lat, lon), float).reshape(-1, 2)
    from src.empire.calculator import laea_forward

    return laea_forward(frame["lat0"], frame["lon0"], lat, lon)


def design(lon, lat, degree: int, centre) -> np.ndarray:
    """Polynomial terms of the paper on Ptolemy's (lon, lat) centred at ``centre`` (lon, lat)."""
    lon = np.asarray(lon, float) - centre[0] + 10.0
    lat = np.asarray(lat, float) - centre[1] + 40.0
    return poly_terms(lon, lat, degree)


def haversine(lat1, lon1, lat2, lon2) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2, float) - np.asarray(lon1, float))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def shrink(s_own, n_own, s_glob, kappa):
    return (n_own * s_own + kappa * s_glob) / (n_own + kappa)


# ----------------------------------------------------------------------------- fitting
def group_loo(xd: np.ndarray, y: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Exact leave-one-group-out OLS predictions (block deletion of the normal equations)."""
    a = np.linalg.pinv(xd.T @ xd)
    beta = a @ xd.T @ y
    e = y - xd @ beta
    out = np.empty_like(y)
    labels, inv = np.unique(groups, return_inverse=True)
    if len(labels) == len(groups):
        h = np.einsum("ij,jk,ik->i", xd, a, xd)
        return y - e / (1.0 - h)[:, None]
    for g in range(len(labels)):
        idx = np.flatnonzero(inv == g)
        xi = xd[idx]
        hm = xi @ a @ xi.T
        delta = a @ xi.T @ np.linalg.solve(np.eye(len(idx)) - hm, e[idx])
        out[idx] = xi @ (beta - delta)
    return out


def resid_en(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """(east, north) km of the true site minus the prediction, at the true latitude."""
    return east_north_km(y[:, 0] - pred[:, 0], y[:, 1] - pred[:, 1], y[:, 0])


def knn_rows(xy_from: np.ndarray, xy_to: np.ndarray, k: int, mask=None) -> np.ndarray:
    """Indices of the ``k`` points of ``xy_to`` nearest to each row of ``xy_from`` (stable)."""
    d = np.hypot(xy_from[:, None, 0] - xy_to[None, :, 0], xy_from[:, None, 1] - xy_to[None, :, 1])
    if mask is not None:
        d = np.where(mask, np.inf, d)
    return np.argsort(d, axis=1, kind="stable")[:, :k]


def local_sigmas(r, nb, s_glob, kappa) -> np.ndarray:
    """``(m, 2, 2)`` shrunk local Σ of the neighbour sets ``nb`` (rows) of residuals ``r``."""
    k = nb.shape[1]
    rn = r[nb]  # (m, k, 2)
    s_own = np.einsum("mki,mkj->mij", rn, rn) / k
    return shrink(s_own, k, np.asarray(s_glob), kappa)


def mahal(r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Mahalanobis length of rows ``r`` under the stacked ``s`` (one 2x2 per row) or one Σ."""
    s = np.asarray(s, float)
    if s.ndim == 2:
        s = np.broadcast_to(s, (len(r), 2, 2))
    det = s[:, 0, 0] * s[:, 1, 1] - s[:, 0, 1] * s[:, 1, 0]
    q = s[:, 1, 1] * r[:, 0] ** 2 - 2 * s[:, 0, 1] * r[:, 0] * r[:, 1] + s[:, 0, 0] * r[:, 1] ** 2
    return np.sqrt(q / det)


def same_group(groups: np.ndarray) -> np.ndarray:
    return groups[:, None] == groups[None, :]


def zone_core(xd, y, groups, frame, cfg) -> dict[str, Any]:
    """LOO residual pool, global Σ, conformal radius and full fit (``src.paper.zones``)."""
    n = len(y)
    pr = group_loo(xd, y, groups)
    r = resid_en(y, pr)
    xy = frame_km(frame, pr[:, 0], pr[:, 1])
    s_g = r.T @ r / n
    k, kappa = int(cfg["k_local"]), float(cfg["kappa"])
    nb = knn_rows(xy, xy, k, same_group(groups))
    d_local = mahal(r, local_sigmas(r, nb, s_g, kappa))
    q = conformal_quantile(d_local, cfg["conformal_level"])
    q68 = conformal_quantile(d_local, cfg["inner_level"])
    beta = np.linalg.lstsq(xd, y, rcond=None)[0]
    return {"pred": pr, "resid": r, "xy": xy, "s_global": s_g, "d_local": d_local, "q": q,
            "q68": q68, "beta": beta, "d_global": mahal(r, s_g)}  # fmt: skip


def sigma_at(core: dict, at: np.ndarray, k: int, kappa: float) -> np.ndarray:
    nb = knn_rows(np.atleast_2d(at), core["xy"], k)
    return local_sigmas(core["resid"], nb, core["s_global"], kappa)


def nested_cov(xd, y, groups, frame, cfg) -> dict[str, float]:
    """Nested leave-one-group-out coverage of the 68 % and 95 % conformal regions
    (``paper_regions``): ``{"cov_68": ..., "cov_95": ...}``."""
    n = len(y)
    k, kappa = int(cfg["k_local"]), float(cfg["kappa"])
    levels = {"cov_68": cfg["inner_level"], "cov_95": cfg["conformal_level"]}
    labels = np.unique(groups)
    inside = {key: np.zeros(n, bool) for key in levels}
    for g in labels:
        te = np.flatnonzero(groups == g)
        tr = np.flatnonzero(groups != g)
        gt = groups[tr]
        pc = group_loo(xd[tr], y[tr], gt)
        rc = resid_en(y[tr], pc)
        xy_c = frame_km(frame, pc[:, 0], pc[:, 1])
        m = len(tr)
        s_g = rc.T @ rc / m
        sg = same_group(gt)
        nb = knn_rows(xy_c, xy_c, k, sg)
        tot = rc.T @ rc
        own = np.einsum("mi,mj->mij", rc, rc)
        grp_sum = np.einsum("ab,bij->aij", sg.astype(float), own)  # sum over the own group
        n_o = m - sg.sum(1)
        s_o = (tot[None] - grp_sum) / n_o[:, None, None]
        rn = rc[nb]
        s_loc = np.einsum("mki,mkj->mij", rn, rn) / k
        cal = mahal(rc, (k * s_loc + kappa * s_o) / (k + kappa))
        qs = {key: conformal_quantile(cal, lv) for key, lv in levels.items()}
        b = np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
        pred = xd[te] @ b
        r0 = resid_en(y[te], pred)
        s_l = sigma_at({"xy": xy_c, "resid": rc, "s_global": s_g},
                       frame_km(frame, pred[:, 0], pred[:, 1]), k, kappa)  # fmt: skip
        d0 = mahal(r0, s_l)
        for key, q in qs.items():
            inside[key][te] = d0 <= q
    return {key: float(v.mean()) for key, v in inside.items()}


def cov1_loo(xd, y, groups) -> float:
    """Leave-one-group-out coverage of the 1σ ellipse with the training Σ (``paper_ellipses``)."""
    p = xd.shape[1]
    d = np.zeros(len(y))
    for g in np.unique(groups):
        te, tr = np.flatnonzero(groups == g), np.flatnonzero(groups != g)
        b = np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
        r_tr = resid_en(y[tr], xd[tr] @ b)
        s = r_tr.T @ r_tr / (len(tr) - p)
        d[te] = mahal(resid_en(y[te], xd[te] @ b), s)
    return float((d <= 1.0).mean())


def blocks_of(df: pd.DataFrame, frame, n_blocks: int, seed: int) -> np.ndarray:
    """k-means blocks of the real sites (``src.splits.spatial_blocks`` in the given frame)."""
    if frame["kind"] == "utm30":
        from src.splits import spatial_blocks

        return spatial_blocks(df, n_blocks, seed)
    from sklearn.cluster import KMeans

    xy = frame_km(frame, df.Modern_Lat, df.Modern_Lon)
    nb = int(min(n_blocks, max(2, len(df) // 8)))
    return KMeans(n_clusters=nb, n_init=10, random_state=seed).fit(xy).labels_.astype(int)


def block_mae(xd, y, labels) -> float:
    out = np.zeros_like(y)
    for b in np.unique(labels):
        te, tr = labels == b, labels != b
        out[te] = xd[te] @ np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
    return float(haversine(y[:, 0], y[:, 1], out[:, 0], out[:, 1]).mean())


def full_axes(xd, y) -> tuple[float, float, float]:
    b = np.linalg.lstsq(xd, y, rcond=None)[0]
    r = resid_en(y, xd @ b)
    return ellipse_axes(r.T @ r / (len(y) - xd.shape[1]))


# ----------------------------------------------------------------------------- kriging
def kriging_fit(xd, y, xy_sites, bins) -> dict[str, Any]:
    """GLS order-1 map with exponential residual covariance + simple kriging weights."""
    from src.paper.spatial_autocorr import fit_exponential, semivariogram

    b0 = np.linalg.lstsq(xd, y, rcond=None)[0]
    r = resid_en(y, xd @ b0)
    fit = fit_exponential(semivariogram(xy_sites, r, bins), float((r**2).sum(1).mean()))
    d = np.hypot(*(xy_sites[:, None, :] - xy_sites[None, :, :]).transpose(2, 0, 1))
    c = fit["partial_sill_km2"] * np.exp(-d / fit["range_km"])
    # Co-located sites (two entries of one modern site, < 1 km apart) with different residuals
    # make C nearly singular when the fitted nugget is 0 (wild GLS trends): then the nugget is at
    # least 1 % of the sill. Otherwise only a 1e-6 jitter (the 98 cities: the paper's fit).
    np.fill_diagonal(d, np.inf)
    floor = KRIGING_DUP_NUGGET if d.min() < KRIGING_DUP_KM else 1e-6
    nug = max(fit["nugget_km2"], floor * (fit["nugget_km2"] + fit["partial_sill_km2"]))
    ci = np.linalg.inv(c + nug * np.eye(len(y)))
    b = np.linalg.solve(xd.T @ ci @ xd, xd.T @ ci @ y)
    return {"b": b, "alpha": ci @ (y - xd @ b), "xy": xy_sites, **fit}


def kriging_predict(kf: dict, x: np.ndarray, loc: np.ndarray) -> np.ndarray:
    """(m, 2) (lat, lon) of the GLS trend plus the kriged residual at ``loc`` (m, 2) km."""
    d = np.hypot(loc[:, None, 0] - kf["xy"][None, :, 0], loc[:, None, 1] - kf["xy"][None, :, 1])
    return x @ kf["b"] + (kf["partial_sill_km2"] * np.exp(-d / kf["range_km"])) @ kf["alpha"]


def kriging_loo(xd, y, xy_sites, groups, frame, bins, at: str = "pred") -> np.ndarray:
    """
    Leave-one-group-out kriged predictions, covariance refitted on every training fold. ``at``:
    where the held-out place is kriged - ``pred`` (its order-1 prediction, what the calculator
    can do for a new place) or ``site`` (its true site, as ``paper_spatial``).
    """
    out = np.zeros_like(y)
    for g in np.unique(groups):
        te, tr = np.flatnonzero(groups == g), np.flatnonzero(groups != g)
        kf = kriging_fit(xd[tr], y[tr], xy_sites[tr], bins)
        if at == "site":
            loc = xy_sites[te]
        else:
            p0 = xd[te] @ np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
            loc = frame_km(frame, p0[:, 0], p0[:, 1])
        out[te] = kriging_predict(kf, xd[te], loc)
    return out


# ----------------------------------------------------------------------------- zones
def zone_nodes(df, core, degree, centre, frame, cfg, land, lons, lats) -> list[dict]:
    """Nodes of every ``grid_step``-th line of Ptolemy's graticule inside the hull and on land."""
    import shapely

    step = int(cfg["grid_step"])
    lg, ltg = np.meshgrid(lons[::step], lats[::step])
    nodes = design(lg.ravel(), ltg.ravel(), degree, centre) @ core["beta"]
    if frame["kind"] == "utm30":  # exactly src.paper.zones.zone_nodes (EPSG:3035 hull and land)
        from src.figures.basemap import project

        nx, ny = project(nodes[:, 1], nodes[:, 0])
        cx, cy = project(df.Modern_Lon.to_numpy(), df.Modern_Lat.to_numpy())
        hull = shapely.MultiPoint(list(zip(cx, cy, strict=True))).convex_hull.buffer(
            cfg["hull_buffer_km"]
        )
        keep = shapely.contains_xy(hull.intersection(land), nx, ny)
    else:
        xy = frame_km(frame, nodes[:, 0], nodes[:, 1])
        sxy = frame_km(frame, df.Modern_Lat, df.Modern_Lon)
        hull = shapely.MultiPoint([tuple(p) for p in sxy]).convex_hull.buffer(cfg["hull_buffer_km"])
        keep = shapely.contains_xy(hull, xy[:, 0], xy[:, 1]) & shapely.contains_xy(
            land, nodes[:, 1], nodes[:, 0]
        )
    k, kappa = int(cfg["k_local"]), float(cfg["kappa"])
    s = sigma_at(core, frame_km(frame, nodes[:, 0], nodes[:, 1]), k, kappa) if len(nodes) else []
    out = []
    for j in np.flatnonzero(keep):
        a, b, az = ellipse_axes(s[j])
        out.append({"ptol_lon": float(lg.ravel()[j]), "ptol_lat": float(ltg.ravel()[j]),
                    "lat": float(nodes[j, 0]), "lon": float(nodes[j, 1]),
                    "s": [float(s[j][0, 0]), float(s[j][0, 1]), float(s[j][1, 1])],
                    "a_km": a, "b_km": b, "azimuth_deg": az})  # fmt: skip
    return out


# ----------------------------------------------------------------------------- one area
def fit_area(
    df: pd.DataFrame,
    frame: dict[str, Any],
    centre: tuple[float, float],
    groups: np.ndarray,
    cfg: dict[str, Any],
    land,
    lons,
    lats,
    seed: int,
    with_site_kriging: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bundle record and metrics of the paper method on one set of known places."""
    y = df[Y_COLS].to_numpy(float)
    groups = np.asarray(groups)
    xy_sites = frame_km(frame, y[:, 0], y[:, 1])
    labels = blocks_of(df, frame, int(cfg["n_blocks"]), seed)
    rec: dict[str, Any] = {"n": int(len(df)), "centre": list(centre), "frame": frame, "models": {}}
    met: dict[str, Any] = {"n": int(len(df)), "n_groups": int(len(np.unique(groups)))}
    for deg in cfg["degrees"]:
        xd = design(df.Ptolemy_Lon, df.Ptolemy_Lat, deg, centre)
        if len(df) <= xd.shape[1] + 3:
            continue
        core = zone_core(xd, y, groups, frame, cfg)
        err = haversine(y[:, 0], y[:, 1], core["pred"][:, 0], core["pred"][:, 1])
        a, b, az = full_axes(xd, y)
        m = {
            "loo_mae_km": float(err.mean()),
            "loo_median_km": float(np.median(err)),
            "block_mae_km": block_mae(xd, y, labels),
            "cov_1sigma": cov1_loo(xd, y, groups),
            **nested_cov(xd, y, groups, frame, cfg),
            "q68": float(core["q68"]),
            "q95": float(core["q"]),
            "axes_km": [a, b, az],
        }
        zones = zone_nodes(df, core, deg, centre, frame, cfg, land, lons, lats)
        m["n_zones"] = len(zones)
        rec["models"][str(deg)] = {
            "degree": deg,
            "coef": core["beta"].tolist(),
            "resid": np.round(core["resid"], 6).tolist(),
            "pxy": np.round(core["xy"], 6).tolist(),
            "s_global": core["s_global"].tolist(),
            "q68": float(core["q68"]),
            "q95": float(core["q"]),
            "zones": zones,
            "loo": np.round(core["pred"], 6).tolist(),
            "metrics": m,
        }
        met[f"degree_{deg}"] = m
    xd1 = design(df.Ptolemy_Lon, df.Ptolemy_Lat, 1, centre)
    kf = kriging_fit(xd1, y, xy_sites, cfg["bins_km"])
    kl = kriging_loo(xd1, y, xy_sites, groups, frame, cfg["bins_km"], "pred")
    ek = haversine(y[:, 0], y[:, 1], kl[:, 0], kl[:, 1])
    core1 = rec["models"]["1"]
    pool = {"xy": np.asarray(core1["pxy"]), "resid": np.asarray(core1["resid"]),
            "s_global": np.asarray(core1["s_global"])}  # fmt: skip
    s_k = local_sigmas(pool["resid"],
                       knn_rows(frame_km(frame, kl[:, 0], kl[:, 1]), pool["xy"],
                                int(cfg["k_local"]), same_group(groups)),
                       pool["s_global"], float(cfg["kappa"]))  # fmt: skip
    dk = mahal(resid_en(y, kl), s_k)
    km = {
        "loo_mae_km": float(ek.mean()),
        "loo_median_km": float(np.median(ek)),
        "ols_loo_mae_km": core1["metrics"]["loo_mae_km"],
        "cov_1sigma": float((dk <= 1).mean()),
        "cov_68": float((dk <= core1["q68"]).mean()),
        "cov_95": float((dk <= core1["q95"]).mean()),
        "at": "order-1 prediction of the place",
    }
    if with_site_kriging:
        ks = kriging_loo(xd1, y, xy_sites, groups, frame, cfg["bins_km"], "site")
        km["loo_mae_km_at_site"] = float(haversine(y[:, 0], y[:, 1], ks[:, 0], ks[:, 1]).mean())
    rec["kriging"] = {
        "b": kf["b"].tolist(),
        "alpha": kf["alpha"].tolist(),
        "xy": np.round(xy_sites, 6).tolist(),
        "nugget_km2": kf["nugget_km2"],
        "partial_sill_km2": kf["partial_sill_km2"],
        "range_km": kf["range_km"],
        "loo": np.round(kl, 6).tolist(),
        "metrics": km,
    }
    met["kriging"] = km
    return rec, met


# ----------------------------------------------------------------------------- mirror of calc.js
class PaperModel:
    """One area of ``paper_models.json`` (Python mirror of ``PaperModel`` in calc.js)."""

    def __init__(self, rec: dict[str, Any], method: dict[str, Any]) -> None:
        self.rec, self.frame, self.centre = rec, rec["frame"], rec["centre"]
        self.k, self.kappa = int(method["k_local"]), float(method["kappa"])
        self.models = {int(d): m for d, m in rec["models"].items()}
        self.kr = rec.get("kriging")

    def coef(self, degree: int) -> np.ndarray:
        return np.asarray(self.models[degree]["coef"], float)

    def sigma(self, degree: int, lat, lon) -> np.ndarray:
        m = self.models[degree]
        core = {"xy": np.asarray(m["pxy"]), "resid": np.asarray(m["resid"]),
                "s_global": np.asarray(m["s_global"])}  # fmt: skip
        return sigma_at(core, frame_km(self.frame, lat, lon), self.k, self.kappa)

    def predict(self, degree: int, plat, plon, kriging: bool = False) -> dict[str, np.ndarray]:
        """(lat, lon), local Σ (km²), its 1σ axes and the radii q68 / q95 (vectorised)."""
        plat, plon = np.atleast_1d(np.asarray(plat, float)), np.atleast_1d(np.asarray(plon, float))
        x = design(plon, plat, degree, self.centre)
        pred = x @ self.coef(degree)
        if kriging:
            if degree != 1:
                raise ValueError("kriging is defined for the order-1 map only")
            kf = {**self.kr, "b": np.asarray(self.kr["b"]), "alpha": np.asarray(self.kr["alpha"]),
                  "xy": np.asarray(self.kr["xy"])}  # fmt: skip
            pred = kriging_predict(kf, x, frame_km(self.frame, pred[:, 0], pred[:, 1]))
        s = self.sigma(degree, pred[:, 0], pred[:, 1])
        ax = np.array([ellipse_axes(si) for si in s])
        return {"lat": pred[:, 0], "lon": pred[:, 1], "sigma": s, "a_km": ax[:, 0],
                "b_km": ax[:, 1], "azimuth_deg": ax[:, 2],
                "q68": np.full(len(pred), self.models[degree]["q68"]),
                "q95": np.full(len(pred), self.models[degree]["q95"])}  # fmt: skip

    def score(self, pred_lat, pred_lon, sigma, site_lat, site_lon, degree: int) -> dict:
        """Mahalanobis distance of sites to predictions, ``P = exp(-d²/2)``, in-68 % and in-95 %."""
        site_lat = np.atleast_1d(site_lat).astype(float)
        site_lon = np.atleast_1d(site_lon).astype(float)
        r = east_north_km(site_lat - pred_lat, site_lon - pred_lon, site_lat)
        d = mahal(r, sigma)
        m = self.models[degree]
        return {"d": d, "P": np.exp(-0.5 * d * d), "inside_68": d <= m["q68"],
                "inside_95": d <= m["q95"],
                "dist_km": haversine(pred_lat, pred_lon, site_lat, site_lon)}  # fmt: skip


def paper_find(
    areas: dict[str, PaperModel],
    cat: pd.DataFrame,
    lat: float,
    lon: float,
    degree: int = 1,
    n: int = 10,
    types: str = "sites",
    kriging: bool = False,
    area: str | None = None,
) -> pd.DataFrame:
    """
    Finder with the paper score (mirror of ``paperFind`` in calc.js): every catalogue entry of the
    area(s) mapped forward, ranked by the Mahalanobis distance ``d`` of the site to its prediction
    under the zone ellipse of the prediction (``P = exp(-d²/2)``). ``area``: the Hispania area key;
    ``None`` for the Empire (each entry uses the model of its region).
    """
    keep = np.ones(len(cat), bool)
    if types == "sites":
        keep &= cat.feature_type.isin(SITE_TYPES).to_numpy()
    rows = []
    for key, pm in areas.items():
        sel = keep & ((cat.region == key).to_numpy() if area is None else np.ones(len(cat), bool))
        if area is not None and key != area:
            continue
        idx = np.flatnonzero(sel)
        if not len(idx):
            continue
        pr = pm.predict(degree, cat.ptol_lat.to_numpy()[idx], cat.ptol_lon.to_numpy()[idx], kriging)
        sc = pm.score(pr["lat"], pr["lon"], pr["sigma"], np.full(len(idx), lat),
                      np.full(len(idx), lon), degree)  # fmt: skip
        rows.append(pd.DataFrame({"index": idx, "pred_lat": pr["lat"], "pred_lon": pr["lon"],
                                  "d_sigma": sc["d"], "P": sc["P"], "in68": sc["inside_68"],
                                  "in95": sc["inside_95"],
                                  "distance_km": sc["dist_km"], "a_km": pr["a_km"],
                                  "b_km": pr["b_km"]}))  # fmt: skip
    out = pd.concat(rows).sort_values(["d_sigma", "index"], kind="stable").head(n)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out.reset_index(drop=True)


def finder_validation(model: PaperModel, df, cat: pd.DataFrame, known_index, groups, degree=1):
    """
    Leave-one-group-out rank of the true catalogue entry of every known place under the paper
    score: the map is refitted without the place (and its site) and its residual is dropped from
    the pool of the zone ellipses (the conformal radius is kept).
    """
    y = df[Y_COLS].to_numpy(float)
    xd = design(df.Ptolemy_Lon, df.Ptolemy_Lat, degree, model.centre)
    m = model.models[degree]
    resid, pxy, groups = np.asarray(m["resid"]), np.asarray(m["pxy"]), np.asarray(groups)
    xe = design(cat.ptol_lon, cat.ptol_lat, degree, model.centre)
    is_site = cat.feature_type.isin(SITE_TYPES).to_numpy()
    out = {"sites": [], "all": []}
    for i in range(len(df)):
        ent = np.flatnonzero(cat.known.to_numpy() == known_index[i])
        if not len(ent):
            continue
        tr = groups != groups[i]
        b = np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
        pe = xe @ b
        pool = {"xy": pxy[tr], "resid": resid[tr], "s_global": resid[tr].T @ resid[tr] / tr.sum()}
        s = sigma_at(pool, frame_km(model.frame, pe[:, 0], pe[:, 1]), model.k, model.kappa)
        r = east_north_km(y[i, 0] - pe[:, 0], y[i, 1] - pe[:, 1], np.full(len(pe), y[i, 0]))
        d = mahal(r, s)
        for space in ("sites", "all"):
            keep = is_site if space == "sites" else np.ones(len(cat), bool)
            if space == "sites" and not is_site[ent[0]]:
                continue
            idx = np.flatnonzero(keep)
            order = idx[np.lexsort((idx, d[idx]))]
            rank = int(np.flatnonzero(order == ent[0])[0]) + 1
            out[space].append((rank, bool(d[ent[0]] <= m["q68"]), bool(d[ent[0]] <= m["q95"])))
    res = {}
    for space, v in out.items():
        if not v:
            continue
        rk = np.array([a for a, _, _ in v])
        res[space] = {"n": len(rk), "top1": float((rk <= 1).mean()),
                      "top5": float((rk <= 5).mean()), "top10": float((rk <= 10).mean()),
                      "median_rank": float(np.median(rk)),
                      "true_entry_in68": float(np.mean([b for _, b, _ in v])),
                      "true_entry_in95": float(np.mean([c for _, _, c in v]))}  # fmt: skip
    return res


# ----------------------------------------------------------------------------- export
def load_catalogue(bundle: Path) -> pd.DataFrame:
    import json

    from src.candidates import CandidateCatalogue

    return CandidateCatalogue(json.loads((bundle / "candidates.json").read_text("utf-8"))).entries


def index_in(models_places: list[dict], df: pd.DataFrame) -> list[int]:
    """Index of every row of ``df`` in the ``places`` list of the bundle's models.json."""
    key = {(p["name"], round(p["ptol_lon"], 4), round(p["ptol_lat"], 4)): i
           for i, p in enumerate(models_places)}  # fmt: skip
    return [key[(c, round(lo, 4), round(la, 4))]
            for c, lo, la in zip(df.City, df.Ptolemy_Lon, df.Ptolemy_Lat, strict=True)]  # fmt: skip


def paper_numbers(paper_dir: Path) -> dict[str, Any]:
    """Headline numbers of the paper (outputs of the ``paper_*`` stages) for the 98."""
    from src.utils.io import read_json

    pc = read_json(paper_dir / "poly_compare/metrics.json")["by_degree"]
    el = read_json(paper_dir / "ellipses/metrics.json")
    rg = read_json(paper_dir / "regions/metrics.json")
    rc = pd.read_csv(paper_dir / "regions/coverage.csv")
    sp = read_json(paper_dir / "spatial/metrics.json")
    zm = read_json(paper_dir / "ellipse_maps/metrics.json")
    out: dict[str, Any] = {"kriging_loo_mae_km": sp["loo"]["gls_mae_km"],
                           "ols_loo_mae_km": sp["loo"]["ols_mae_km"]}  # fmt: skip
    for d in ("1", "2", "3"):
        cov1 = [c["observed"] for c in el["coverage"]
                if c["degree"] == int(d) and c["sigma"] == "global" and c["k"] == 1.0]  # fmt: skip
        cov95 = [c["observed"] for c in rg["at_level"] if c["split"] == "loo"
                 and c["degree"] == int(d) and c["region"] == "conformal_local"]  # fmt: skip
        cov68 = rc[(rc.split == "loo") & (rc.degree == int(d)) & (rc.region == "conformal_local")
                   & np.isclose(rc.level, 0.68)].observed.tolist()  # fmt: skip
        ax = [a for a in el["axes"] if a["degree"] == int(d)]
        out[d] = {
            "loo_mae_km": pc[d]["loo_mae_km"],
            "block_mae_km": pc[d]["spatial_mae_km"],
            "bic": pc[d]["bic_joint"],
            "cov_1sigma": cov1[0] if cov1 else None,
            "cov_68": cov68[0] if cov68 else None,
            "cov_95": cov95[0] if cov95 else None,
            "q68": zm[f"degree_{d}"]["q68_sigma"],
            "q95": zm[f"degree_{d}"]["q95_sigma"],
            "n_zones": zm[f"degree_{d}"]["n_zones"],
            "axes_km": [ax[0]["a_km"], ax[0]["b_km"], ax[0]["azimuth_deg"]] if ax else None,
        }
    return out


def method_cfg(params: dict) -> dict[str, Any]:
    em = params["paper"]["ellipse_maps"]
    return {
        "k_local": int(em["k_local"]),
        "kappa": float(em["kappa"]),
        "conformal_level": float(em["conformal_level"]),
        "inner_level": float(em["inner_level"]),
        "grid_step": int(em["grid_step"]),
        "hull_buffer_km": float(em["hull_buffer_km"]),
        "degrees": [int(d) for d in em["degrees"]],
        "bins_km": list(params["paper"]["spatial_autocorr"]["bins_km"]),
        "n_blocks": int(params["paper"]["splits"]["spatial"]["n_blocks"]),
    }


def _compare(fit: dict, paper: dict) -> dict[str, float]:
    """Largest absolute difference between the refit of the 98 and the paper outputs."""
    diff = {}
    for d in ("1", "2", "3"):
        m = fit["models"][d]["metrics"]
        for k in ("loo_mae_km", "block_mae_km", "cov_1sigma", "cov_68", "cov_95", "q68", "q95"):
            diff[f"{k}_{d}"] = abs(m[k] - paper[d][k])
        diff[f"n_zones_{d}"] = abs(m["n_zones"] - paper[d]["n_zones"])
        diff[f"axes_{d}"] = float(np.max(np.abs(np.subtract(m["axes_km"], paper[d]["axes_km"]))))
    diff["kriging_at_site"] = abs(fit["kriging"]["metrics"]["loo_mae_km_at_site"]
                                  - paper["kriging_loo_mae_km"])  # fmt: skip
    return diff


def export_hispania(args, params) -> None:
    from src import __version__
    from src.figures.basemap import Basemap
    from src.utils.io import read_json, write_json

    cfg = method_cfg(params)
    seed = int(params["random_seed"])
    land = Basemap.from_cache(args.geodata).land
    frame = {"kind": "utm30"}
    models = read_json(Path(args.bundle) / "models.json")
    cat = load_catalogue(Path(args.bundle))
    paper = paper_numbers(Path(args.paper_dir))
    out = {"name": "Ptolemy calculator - the paper method", "version": __version__,
           "method": {k: cfg[k] for k in ("k_local", "kappa", "conformal_level", "inner_level",
                                          "grid_step",
                                          "hull_buffer_km", "degrees")},
           "areas": {}}  # fmt: skip
    metrics: dict[str, Any] = {}
    datasets = (
        ("h98", args.data98, "Hispania, 98 cities (validated, JCH paper)"),
        ("h241", args.data241, "Hispania, 241 places (less certain identifications)"),
    )
    for key, path, label in datasets:
        df = pd.read_csv(path)
        groups = np.arange(len(df))
        rec, met = fit_area(df, frame, (10.0, 40.0), groups, cfg, land, LONS, LATS, seed,
                            with_site_kriging=True)  # fmt: skip
        rec["label"], rec["validated"] = label, key == "h98"
        rec["place_index"] = index_in(models["places"], df)
        rec["groups"] = groups.tolist()
        pm = PaperModel(rec, out["method"])
        rec["finder_validation"] = finder_validation(pm, df, cat, rec["place_index"], groups)
        met["finder_validation"] = rec["finder_validation"]
        if key == "h98":
            rec["paper"] = paper
            met["paper"] = paper
            met["refit_minus_paper"] = _compare(rec, paper)
        out["areas"][key] = rec
        metrics[key] = met
    n_blocks = int(params["cv"]["spatial"]["n_blocks"])
    out["other_models"] = other_models_blocks(models, Path(args.cv_spatial), n_blocks)
    metrics["other_models"] = out["other_models"]
    write_bundle(out, args.output)
    write_json(metrics, args.metrics)
    _report(metrics)


def other_models_blocks(models: dict, cv_dir: Path, n_blocks: int) -> dict[str, Any]:
    """Spatial-block errors of the circle methods of ``models.json`` (stage ``cv_spatial``).

    Same evaluation set as their leave-one-out errors (the 98 cities), but with the pipeline's
    own k-means blocks (``cv.spatial.n_blocks``, 25), not the paper's 10.
    """
    from src.utils.io import read_json

    out: dict[str, Any] = {}
    for m in models["methods"]:
        cell = m["cell"]
        path = cv_dir / cell["data"] / cell["model"] / "metrics.json"
        if not path.exists():
            continue
        cv = read_json(path)
        e98 = cv["post"][cell["post"]]["E98"]
        out[m["id"]] = {"block_mae_km": round(float(e98["mae_km"]), 4),
                        "loo_mae_km": m["loo_metrics"]["mae_km"],
                        "n_blocks": n_blocks}  # fmt: skip
    return out


def export_empire(args, params) -> None:
    import shapely

    from src import __version__
    from src.utils.io import read_json, write_json

    cfg = method_cfg(params)
    seed = int(params["random_seed"])
    gj = read_json(Path(args.geodata) / "ne_10m_land.geojson")
    land = shapely.union_all([shapely.geometry.shape(f["geometry"]) for f in gj["features"]])
    models = read_json(Path(args.bundle) / "models.json")
    cat = load_catalogue(Path(args.bundle))
    places = pd.read_csv(args.data)
    regions = pd.read_csv(args.regions)
    out = {"name": "Ptolemy calculator - the paper method (Roman Empire)", "version": __version__,
           "method": {k: cfg[k] for k in ("k_local", "kappa", "conformal_level", "inner_level",
                                          "grid_step",
                                          "hull_buffer_km", "degrees")},
           "areas": {}}  # fmt: skip
    metrics: dict[str, Any] = {}
    for reg in regions.itertuples():
        df = places[places.region_id == reg.region_id].reset_index(drop=True)
        frame = {"kind": "laea", "lat0": float(reg.lat0), "lon0": float(reg.lon0)}
        centre = (float(round(df.Ptolemy_Lon.mean())), float(round(df.Ptolemy_Lat.mean())))
        lons = np.arange(math.floor(df.Ptolemy_Lon.min() / 2) * 2, df.Ptolemy_Lon.max() + 2, 1)
        lats = np.arange(math.floor(df.Ptolemy_Lat.min() / 2) * 2, df.Ptolemy_Lat.max() + 2, 1)
        groups = df.site_id.to_numpy()
        rec, met = fit_area(df, frame, centre, groups, cfg, land, lons, lats, seed)
        rec["label"], rec["validated"] = reg.region, False
        rec["place_index"] = index_in(models["places"], df)
        rec["groups"] = pd.factorize(groups)[0].tolist()
        pm = PaperModel(rec, out["method"])
        sub = cat[cat.region == reg.region_id].copy()
        rec["finder_validation"] = finder_validation(pm, df, sub, rec["place_index"], groups)
        met["finder_validation"] = rec["finder_validation"]
        out["areas"][reg.region_id] = rec
        metrics[reg.region_id] = met
        print(reg.region_id, len(df), {k: round(v["loo_mae_km"], 1) for k, v in met.items()
                                       if k.startswith("degree") or k == "kriging"})  # fmt: skip
    write_bundle(out, args.output)
    write_json(metrics, args.metrics)
    _report(metrics)


def write_bundle(obj: Any, path: str | Path) -> None:
    """Compact JSON for the browser (the bundle size is budgeted in the calculator tests)."""
    from src.utils.io import _default

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, separators=(",", ":"), default=_default, allow_nan=False)
    path.write_text(text + "\n")


def _report(metrics: dict) -> None:
    for key, met in metrics.items():
        if "n" not in met:  # e.g. other_models
            continue
        row = {k: (round(v["loo_mae_km"], 1), round(v.get("block_mae_km", float("nan")), 1),
                   round(v["cov_1sigma"], 3), round(v["cov_68"], 3), round(v["cov_95"], 3))
               for k, v in met.items() if k.startswith("degree") or k == "kriging"}  # fmt: skip
        print(key, met["n"], row)


def main(argv: list[str] | None = None) -> None:
    from src.utils.params import load_params

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--empire", action="store_true")
    ap.add_argument("--data98", default="outputs/paper/data/places98.csv")
    ap.add_argument("--data241", default="outputs/data/places.csv")
    ap.add_argument("--data", default="outputs/empire/data/places.csv")
    ap.add_argument("--regions", default="outputs/empire/data/regions.csv")
    ap.add_argument("--paper-dir", default="outputs/paper")
    ap.add_argument("--cv-spatial", default="outputs/cv_spatial")
    ap.add_argument("--geodata", default="data/geodata")
    ap.add_argument("--bundle", default="calculator")
    ap.add_argument("--output", default="calculator/paper_models.json")
    ap.add_argument("--metrics", default="outputs/calculator/paper/metrics.json")
    args = ap.parse_args(argv)
    params = load_params()
    Path(args.metrics).parent.mkdir(parents=True, exist_ok=True)
    (export_empire if args.empire else export_hispania)(args, params)


if __name__ == "__main__":
    main()
