"""Aggregation, paired tests and best-method selection."""

import numpy as np

from src.aggregate import holm, label, paired_tests, results_markdown, select_best, summary_table
from tests.helpers import run_all

PARAMS = {
    "random_seed": 0,
    "stats": {
        "baseline": {"data": "d0_98", "model": "linear", "post": "none"},
        "eval_set": "E98",
        "alpha": 0.05,
        "bootstrap": 200,
    },
    "selection": {"split": "spatial", "metric": "mae_km"},
    "recommended": {"data": "d1_241", "model": "linear", "post": "none"},
}


def test_holm_matches_definition():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_summary_tests_and_selection():
    from tests.helpers import synthetic_places

    preds, _ = run_all(synthetic_places(100, noise_deg=0.15))
    summary = summary_table(preds)
    assert {"r2_lat", "r2_lon", "r2_km", "coverage_90"} <= set(summary.columns)
    assert len(summary) == 2 * 5 * 3  # split x (4 cells + raw) x eval set
    tests = paired_tests(preds, PARAMS)
    assert len(tests) == 2 * 3  # every fitted non-baseline cell, per split
    assert {"holm_p", "ci95_low", "ci95_high", "significant"} <= set(tests.columns)
    best = select_best(summary, PARAMS)
    # the per-province model is the true generating process: it must win
    assert best["best"]["model"] == "province_pooled"
    assert best["recommended"] == PARAMS["recommended"]
    md = results_markdown(summary, tests, best)
    assert "recommended" in md and "baseline" in md and "R² lat" in md


def test_label_is_plain_language():
    key = {"data": "d1_241", "model": "linear", "post": "prior"}
    assert label(key) == "linear map, 241 places + terrain prior"
