"""Regression test: the new code reproduces the published baseline (old folds on the 98)."""

import numpy as np
import pandas as pd
import pytest

from src.metrics import haversine_km
from src.model import LinearMap
from src.splits import make_splits

MULLER98 = "data/roman_cities_98_curated_muller.xlsx"
# python -m src.experiments -d muller98 -m polynomial1 --repeats 5 --split {random,spatial}
# (feat/clear-figures @ 4e74541): MAE of the linear baseline in km
LEGACY = {"random": 69.146, "spatial": 70.755}


@pytest.mark.parametrize("split", ["random", "spatial"])
def test_linear_baseline_matches_legacy_numbers(split):
    df = pd.read_excel(MULLER98).reset_index(drop=True)
    maes = {}
    for rep, _, tr, te in make_splits(df, 5, 5, split, 42):
        pred = LinearMap().fit(df.iloc[tr]).predict(df.iloc[te])
        t = df.iloc[te]
        err = haversine_km(t.Modern_Lat, t.Modern_Lon, pred[:, 0], pred[:, 1])
        maes.setdefault(rep, []).extend(err.tolist())
    mae = float(np.mean([np.mean(v) for v in maes.values()]))
    assert abs(mae - LEGACY[split]) < 0.2
