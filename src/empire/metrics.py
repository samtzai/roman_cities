"""Error metrics of the empire-wide experiments (km, R² in the regional projections)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.empire.projection import Laea
from src.metrics import r2


def projected_km(df: pd.DataFrame, regions: pd.DataFrame, lat: str, lon: str) -> np.ndarray:
    """(lat, lon) columns of ``df`` projected with the LAEA of each row's region (km)."""
    out = np.zeros((len(df), 2))
    centre = regions.set_index("region_id")[["lat0", "lon0"]]
    rid = df.region_id.to_numpy()
    for r in set(rid):
        s = rid == r
        out[s] = Laea(*centre.loc[r]).forward(df[lat].to_numpy()[s], df[lon].to_numpy()[s])
    return out


def r2_regional_km(pred: pd.DataFrame, regions: pd.DataFrame) -> float:
    """R² of the 2-D position in each region's projection (SSE and SST summed over regions)."""
    sse = sst = 0.0
    for _, g in pred.groupby("region_id"):
        t = projected_km(g, regions, "true_lat", "true_lon")
        p = projected_km(g, regions, "pred_lat", "pred_lon")
        sse += float(((t - p) ** 2).sum())
        sst += float(((t - t.mean(axis=0)) ** 2).sum())
    return 1.0 - sse / sst if sst > 0 else float("nan")


def error_summary(g: pd.DataFrame, regions: pd.DataFrame | None = None) -> dict[str, float]:
    """MAE / median / p90 / RMSE / max (km), R², and coverage of the radii when present."""
    err = g.err_km.to_numpy()
    out = {
        "n": int(len(err)),
        "mae_km": float(err.mean()),
        "median_km": float(np.median(err)),
        "p90_km": float(np.quantile(err, 0.9)),
        "rmse_km": float(np.sqrt((err**2).mean())),
        "max_km": float(err.max()),
        "r2_lat": r2(g.true_lat, g.pred_lat),
        "r2_lon": r2(g.true_lon, g.pred_lon),
    }
    if regions is not None:
        out["r2_km"] = r2_regional_km(g, regions)
    if "inside_90" in g and g.inside_90.notna().all():
        out["coverage_80"] = float(g.inside_80.mean())
        out["coverage_90"] = float(g.inside_90.mean())
        out["radius_90_km"] = float(g.radius_90.mean())
    return out
