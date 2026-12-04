"""Per-city confidence report, calibration tables and the suspects list."""

import numpy as np
import pandas as pd

from src.confidence import calibration_row, calibration_table, city_table, reliability
from src.run_cv import run_cell
from src.splits import make_splits
from src.suspects import find_suspects
from tests.helpers import cell, synthetic_places

KEY = {"data": "d1_241", "model": "province_pooled", "post": "none"}


def _preds(df, split="spatial"):
    p, _ = run_cell(cell(df), list(make_splits(df, 5, 3, split, 42, 10)))
    for k, v in reversed({"split": split, **{k: v for k, v in KEY.items() if k != "post"}}.items()):
        p.insert(0, k, v)
    return p


def test_city_table_has_the_requested_columns():
    df = synthetic_places(120, noise_deg=0.2)
    df.loc[5, "Modern_Lat"] += 4
    sus = find_suspects(df, {"kind": "province_linear"}, 3.0, 5, 2, 0)
    assert sus.iloc[0].City == "P5" and sus.iloc[0].suspect
    for split in ("spatial", "loo"):
        t = city_table(_preds(df, split), sus, split)
        need = {"City", "pred_lat", "pred_lon", "true_lat", "true_lon", "err_km", "radius_80"}
        need |= {"radius_90", "inside_80", "inside_90", "confidence_level", "suspect"}
        assert need <= set(t.columns)
        assert len(t) == len(df) and t.City.is_unique
        assert t.loc[t.City == "P5", "suspect"].item()


def test_calibration_and_reliability():
    df = synthetic_places(150, noise_deg=0.25)
    preds = _preds(df)
    row = calibration_row(preds)
    assert 0.5 < row["coverage_90"] <= 1 and row["radius_90_km"] > row["radius_80_km"]
    assert abs(row["share_alta"] + row["share_media"] + row["share_baja"] - 1) < 1e-9
    cal = calibration_table(preds)
    assert set(cal.eval_set) == {"E98", "Eall"}
    rel = reliability(preds, {"best": KEY})
    emp = rel.sort_values("nominal").empirical.to_numpy()
    assert (np.diff(emp) >= 0).all()
    assert isinstance(rel, pd.DataFrame) and rel.nominal.max() == 0.95
