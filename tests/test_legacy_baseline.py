"""Regression test: leave-one-out error of the linear baseline on the curated Müller 98 file.

The published baseline of ``feat/clear-figures`` was scored with spatial CV (70.755 km); the
pipeline now uses leave-one-out only, so this pins the leave-one-out number of the same linear map
on the same 98 cities (it equals the baseline cell of the pipeline, 68.08 km).
"""

import numpy as np
import pandas as pd

from src.metrics import haversine_km
from src.model import LinearMap
from src.splits import make_splits

MULLER98 = "data/roman_cities_98_curated_muller.xlsx"
LOO_MAE_KM = 68.078


def test_linear_baseline_loo_on_muller98():
    df = pd.read_excel(MULLER98).reset_index(drop=True)
    err = []
    for _, _, tr, te in make_splits(df):
        pred = LinearMap().fit(df.iloc[tr]).predict(df.iloc[te])
        t = df.iloc[te]
        err += haversine_km(t.Modern_Lat, t.Modern_Lon, pred[:, 0], pred[:, 1]).tolist()
    assert abs(float(np.mean(err)) - LOO_MAE_KM) < 0.05
