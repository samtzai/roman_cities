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
    "selection": {"split": "loo", "metric": "mae_km"},
    "reference": {"data": "d1_241", "model": "linear", "post": "none"},
}


def test_holm_matches_definition():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])


def test_summary_tests_and_selection():
    from tests.helpers import synthetic_places

    preds, _ = run_all(synthetic_places(100, noise_deg=0.15))
    summary = summary_table(preds)
    assert {"r2_lat", "r2_lon", "r2_km", "coverage_90"} <= set(summary.columns)
    assert len(summary) == 5 * 3  # (4 cells + raw) x eval set
    tests = paired_tests(preds, PARAMS)
    assert len(tests) == 3  # every fitted non-baseline cell
    assert {"holm_p", "ci95_low", "ci95_high", "significant"} <= set(tests.columns)
    best = select_best(summary, PARAMS)
    # the per-province model is the true generating process: it must win
    assert best["best"]["model"] == "province_pooled"
    assert best["reference"] == PARAMS["reference"]
    md = results_markdown(summary, tests, best)
    assert "reference" in md and "baseline" in md and "R² lat" in md and "spatial" not in md


def test_label_is_plain_language():
    key = {"data": "d1_241", "model": "linear", "post": "prior"}
    assert label(key) == "linear map, 241 places + terrain prior"


def test_error_by_type():
    from src.aggregate import error_by_type, type_markdown
    from tests.helpers import synthetic_places

    df = synthetic_places(80, noise_deg=0.15)
    df.loc[:9, "place_type"] = "cape"
    preds, _ = run_all(df)
    best = {
        "baseline": PARAMS["stats"]["baseline"],
        "reference": PARAMS["reference"],
        "best": {"data": "d1_241", "model": "province_pooled", "post": "none"},
    }
    t = error_by_type(preds, df, best)
    assert set(t.place_type) == {"city", "cape"} and set(t.method) == set(best)
    assert t[t.place_type == "cape"].n.eq(10).all()
    assert "| cape | 10 |" in type_markdown(t)
