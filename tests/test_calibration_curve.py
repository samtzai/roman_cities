"""Reliability curve: conformal quantile at every level, consistent with the cv stage."""

import numpy as np
import pandas as pd
import pytest

import src.run_ellipses as rell
from src.calibration_curve import (
    binomial_band,
    curve_table,
    fold_hits,
    level_grid,
    worst_deviation,
)
from src.run_cv import run_cell
from src.splits import make_splits
from tests.helpers import MODELS, UNC, cell, synthetic_places

ELL = {"variants": ["global", "province"], "adaptive": [True], "kappa": 10.0, "k_local": 10}


def test_level_grid_and_band():
    lv = level_grid(0.5, 0.99, 0.01)
    assert len(lv) == 50 and lv[0] == 0.5 and lv[-1] == 0.99
    lo, hi = binomial_band(241, np.array([0.5, 0.9]))
    assert (lo < [0.5, 0.9]).all() and (hi > [0.5, 0.9]).all()
    assert hi[1] - lo[1] < hi[0] - lo[0]  # narrower near the edges
    assert lo[1] == pytest.approx(0.859, abs=0.005) and hi[1] == pytest.approx(0.938, abs=0.005)


def test_worst_deviation_finds_the_largest_gap():
    lv = np.array([0.5, 0.6, 0.7])
    hits = {"circle": np.zeros((10, 3), bool)}
    hits["circle"][:6, 0] = True  # 0.6 at 0.5 -> +0.1
    hits["circle"][:6, 1] = True  # 0.6 at 0.6 -> 0
    hits["circle"][:5, 2] = True  # 0.5 at 0.7 -> -0.2
    w = worst_deviation(curve_table(hits, lv))["circle"]
    assert w["max_abs_deviation"] == pytest.approx(0.2) and w["at_level"] == 0.7
    assert w["signed"] == pytest.approx(-0.2)


def test_curve_matches_the_cv_stage_and_is_monotone():
    df = synthetic_places(60, noise_deg=0.2)
    folds = list(make_splits(df))
    preds, _ = run_cell(cell(df), folds)  # province_pooled, post "none"
    rell._CELL = rell.Cell(df, "all", MODELS["province_pooled"], UNC, ELL, 5, 42, preds)
    levels = level_grid(0.5, 0.99, 0.01)
    res = [fold_hits(f, levels, "none") for f in folds]
    hits = {r: np.stack([x[r] for x in res]) for r in res[0]}
    for h in hits.values():  # a higher level never loses a place
        assert (np.diff(h.astype(int), axis=1) >= 0).all()
    cov = hits["circle"].mean(axis=0)
    i80, i90 = int(np.argmin(abs(levels - 0.8))), int(np.argmin(abs(levels - 0.9)))
    assert cov[i80] == pytest.approx(preds.inside_80.mean())
    assert cov[i90] == pytest.approx(preds.inside_90.mean())


def test_calibration_figure_is_single_column(tmp_path):
    from PIL import Image

    from src.figures.calibration import fig_calibration
    from src.figures.style import MM, make_style, use_style

    lv = level_grid(0.5, 0.99, 0.01)
    rng = np.random.default_rng(0)
    hits = {r: rng.random((241, 1)) < lv for r in ("circle", "ellipse_global")}
    curve = curve_table(hits, lv)
    st = make_style("paper", {"single_mm": 88, "double_mm": 183, "dpi": 300, "font_pt": 7})
    with use_style(st):
        png, pdf = fig_calibration(curve, tmp_path)
    w_mm = Image.open(png).size[0] / 300 / MM
    assert 0.85 * 88 <= w_mm <= 88.5
    assert b"FontFile2" in open(pdf, "rb").read()
    with use_style(make_style("slides")):
        assert fig_calibration(pd.DataFrame(curve), tmp_path / "s")
