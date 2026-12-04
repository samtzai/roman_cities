"""Error metrics in km (haversine) and R² for predicted modern coordinates."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km between two sets of (lat, lon) points in degrees."""
    lat1, lon1, lat2, lon2 = (
        np.radians(np.asarray(v, dtype=float)) for v in (lat1, lon1, lat2, lon2)
    )
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def r2(y_true, y_pred) -> float:
    """Coefficient of determination of a 1-D or multi-column target (pooled over columns)."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if len(y_true) < 2:
        return float("nan")
    ss_res = float(((y_true - y_pred) ** 2).sum())
    ss_tot = float(((y_true - y_true.mean(axis=0)) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def r2_km(true_lat, true_lon, pred_lat, pred_lon) -> float:
    """Overall R² of the 2-D position in projected km (ETRS89 / UTM 30N)."""
    from src.site_prior import to_km

    return r2(to_km(true_lat, true_lon), to_km(pred_lat, pred_lon))


def error_metrics(true_lat, true_lon, pred_lat, pred_lon) -> dict[str, float]:
    """MAE / median / p90 / RMSE / max in km and R² (lat, lon, 2-D km) of one prediction set."""
    err = haversine_km(true_lat, true_lon, pred_lat, pred_lon)
    return {
        "n": int(len(err)),
        "mae_km": float(err.mean()),
        "median_km": float(np.median(err)),
        "p90_km": float(np.quantile(err, 0.9)),
        "rmse_km": float(np.sqrt((err**2).mean())),
        "max_km": float(err.max()),
        "r2_lat": r2(true_lat, pred_lat),
        "r2_lon": r2(true_lon, pred_lon),
        "r2_km": r2_km(true_lat, true_lon, pred_lat, pred_lon),
    }


EVAL_SETS = ("E98", "Enew", "Eall")


def eval_mask(pred, eval_set: str) -> np.ndarray:
    """Rows of a predictions table that belong to an evaluation set."""
    orig = pred["is_original98"].astype(bool).to_numpy()
    if eval_set == "E98":
        return orig
    if eval_set == "Enew":
        return ~orig
    if eval_set == "Eall":
        return np.ones(len(pred), bool)
    raise ValueError(f"Unknown evaluation set {eval_set!r}")


def repeat_metrics(pred) -> dict[str, float]:
    """
    Metrics of a held-out predictions table (one cell, one post, one evaluation set).

    Every repeat covers each place once; metrics are computed on the pooled out-of-fold
    predictions of each repeat and averaged over repeats (``mae_km_sd`` = std over repeats).
    Coverage and the Spearman correlation between the predicted 90 % radius and the error are
    included when the table has radii.
    """
    from scipy.stats import spearmanr

    per_rep = []
    for _, g in pred.groupby("repeat"):
        m = error_metrics(g.true_lat, g.true_lon, g.pred_lat, g.pred_lon)
        if "radius_90" in g and g.radius_90.notna().all():
            m["coverage_80"] = float(g.inside_80.mean())
            m["coverage_90"] = float(g.inside_90.mean())
            m["coverage_90_global"] = float(g.inside_90_global.mean())
            m["radius_80_km"] = float(g.radius_80.mean())
            m["radius_90_km"] = float(g.radius_90.mean())
            rho = spearmanr(g.radius_90, g.err_km).statistic if g.radius_90.nunique() > 1 else 0
            m["spearman_radius_error"] = float(rho)
        per_rep.append(m)
    keys = per_rep[0].keys()
    out = {k: float(np.mean([m[k] for m in per_rep])) for k in keys}
    out["n"] = int(per_rep[0]["n"])
    out["mae_km_sd"] = (
        float(np.std([m["mae_km"] for m in per_rep], ddof=1)) if len(per_rep) > 1 else 0.0
    )
    out["repeats"] = len(per_rep)
    return out
