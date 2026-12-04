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
