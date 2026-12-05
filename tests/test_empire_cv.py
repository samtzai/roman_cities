"""One empire experiment cell, aggregation and figures on synthetic places (no files)."""

import json

import numpy as np
import pandas as pd
import pytest

from src.empire import aggregate
from src.empire.metrics import error_summary
from src.empire.projection import region_centres
from src.empire.run_cv import Cell, run_cell, summarise
from src.empire.splits import build_splits
from src.splits import load_folds
from src.utils.io import write_json
from tests.helpers_empire import MODELS, synthetic_empire

UNC = {"levels": [0.8, 0.9], "features": ["log_gap", "log_nbr_err", "low_conf"]}
CFG = {
    "stats": {
        "baseline": {"model": "global", "post": "none"},
        "alpha": 0.05,
        "min_region_test": 10,
    },
    "selection": {"metric": "mae_km"},
    "reference": {"model": "global", "post": "none"},
}


def _cell(df, model):
    return Cell(df, region_centres(df), MODELS[model], UNC, 3, 0, ("none",))


def _folds(df, tmp_path):
    write_json(build_splits(df), tmp_path / "s.json")
    return load_folds(tmp_path / "s.json")


def _regions(df):
    c = region_centres(df)
    return pd.DataFrame([{"region_id": r, "lat0": la, "lon0": lo} for r, (la, lo) in c.items()])


def test_held_out_labels_never_influence_their_prediction(tmp_path):
    df = synthetic_empire(60, noise_deg=0.02)
    folds = _folds(df, tmp_path)
    base, _ = run_cell(_cell(df, "province_pooled"), folds)
    bad = df.copy()
    bad.loc[folds[0][3], "Modern_Lat"] += 5.0
    moved, _ = run_cell(_cell(bad, "province_pooled"), folds[:1])
    a = base[base.fold == 1].reset_index(drop=True)
    np.testing.assert_allclose(a.pred_lat, moved.reset_index(drop=True).pred_lat)
    np.testing.assert_allclose(a.radius_90, moved.reset_index(drop=True).radius_90)


def test_cell_outputs_and_summary(tmp_path):
    df = synthetic_empire(90, noise_deg=0.02)
    preds, maps = run_cell(_cell(df, "province_pooled"), _folds(df, tmp_path))
    assert len(preds) == len(df) and len(maps) == len(df)
    assert {"err_km", "radius_80", "radius_90", "pit", "confidence_level", "region_id"} <= set(
        preds.columns
    )
    assert "centres" not in maps[0] and set(maps[0]["regions"]) <= {"R1", "R2"}
    s = summarise(preds, _regions(df))["none"]
    assert s["n"] == len(df) and 0 < s["coverage_90"] <= 1 and s["r2_km"] > 0.5


def test_error_summary_has_regional_r2():
    df = synthetic_empire(30)
    g = df.assign(
        true_lat=df.Modern_Lat,
        true_lon=df.Modern_Lon,
        pred_lat=df.Modern_Lat,
        pred_lon=df.Modern_Lon,
        err_km=0.0,
    )
    s = error_summary(g, _regions(df))
    assert s["mae_km"] == 0 and s["r2_km"] == pytest.approx(1.0)


def test_holm_is_monotone_and_bounded():
    p = np.array([0.001, 0.04, 0.03, 0.5])
    adj = aggregate.holm(p)
    assert (adj >= p).all() and adj.max() <= 1 and adj[0] == pytest.approx(0.004)
    assert adj[2] <= adj[1] + 1e-12 or adj[1] <= adj[2] + 1e-12


def test_paired_tests_and_best(tmp_path):
    df = synthetic_empire(150, noise_deg=0.02)
    folds = _folds(df, tmp_path)
    preds = pd.concat(
        [run_cell(_cell(df, m), folds)[0].assign(model=m) for m in ("global", "province_pooled")]
    )
    tests = aggregate.paired_tests(preds, CFG)
    assert set(tests.model) == {"province_pooled"} and "empire" in set(tests.scope)
    emp = tests[tests.scope == "empire"].iloc[0]
    assert emp.delta_mean_km < 0 and emp.significant
    summary = aggregate.summary_table(preds, _regions(df))
    assert aggregate.select_best(summary, CFG)["best"]["model"] == "province_pooled"
    md = aggregate.results_markdown(summary, tests, aggregate.select_best(summary, CFG))
    assert "province_pooled" in md
    json.dumps(aggregate.select_best(summary, CFG))
