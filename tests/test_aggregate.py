"""Aggregation, paired tests and best-method selection."""

import numpy as np
import pandas as pd

from src.aggregate import cell_groups, holm, paired_tests, select_best, summary_table
from src.run_cv import Cell, run_cell
from src.splits import make_splits
from tests.helpers import synthetic_places

PARAMS = {
    "random_seed": 0,
    "experiments": {
        "data": ["d0_98", "d1_241"],
        "model": ["linear", "province_pooled"],
        "cleaning": ["none"],
        "split": ["random", "spatial"],
    },
    "ablation_cleaning": {"data": [], "model": [], "cleaning": [], "split": []},
    "ablation_edition": {"data": [], "model": [], "cleaning": [], "split": []},
    "stats": {
        "baseline": {"data": "d0_98", "model": "linear", "cleaning": "none", "post": "none"},
        "eval_set": "E98",
        "alpha": 0.05,
        "bootstrap": 200,
    },
    "selection": {"split": "spatial", "metric": "mae_km"},
}
MODELS = {"linear": {"kind": "linear"}, "province_pooled": {"kind": "province_linear", "alpha": 5}}


def _preds():
    df = synthetic_places(120, noise_deg=0.15)
    out = []
    for split in ("random", "spatial"):
        folds = list(make_splits(df, 5, 2, split, 42, 10))
        for data, subset in (("d0_98", "original"), ("d1_241", "all")):
            for model, spec in MODELS.items():
                cell = Cell(df, subset, spec, {"method": "none"}, {}, 5, 42, ("none",))
                p, _ = run_cell(cell, folds)
                p.insert(0, "cleaning", "none")
                p.insert(0, "model", model)
                p.insert(0, "data", data)
                p.insert(0, "split", split)
                out.append(p)
    return pd.concat(out, ignore_index=True)


def test_holm_matches_definition():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_summary_tests_and_selection():
    preds = _preds()
    groups = cell_groups(PARAMS)
    summary = summary_table(preds, groups)
    assert {"r2_lat", "r2_lon", "r2_km", "coverage_90"} <= set(summary.columns)
    assert len(summary) == 2 * 2 * 2 * 3  # split x data x model x eval set
    tests, clean = paired_tests(preds, PARAMS, groups)
    assert len(tests) == 2 * 3  # every non-baseline cell, per split
    assert {"holm_p", "ci95_low", "ci95_high", "significant"} <= set(tests.columns)
    assert clean.empty
    best = select_best(summary, PARAMS)
    # the per-province model is the true generating process: it must win
    assert best["best"]["model"] == "province_pooled"
