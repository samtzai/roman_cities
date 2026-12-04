"""Sanity checks of the dvc pipeline outputs (stage ``test_stage``; skipped before a run)."""

from pathlib import Path

import pandas as pd
import pytest

from src.utils.io import read_json

OUT = Path("outputs")
pytestmark = pytest.mark.skipif(
    not (OUT / "final" / "model.json").exists(), reason="run `dvc repro` first"
)


def test_summary_covers_every_cell():
    s = pd.read_csv(OUT / "reports" / "summary.csv")
    assert {"mae_km", "median_km", "p90_km", "r2_lat", "r2_lon", "r2_km"} <= set(s.columns)
    assert set(s.split) == {"random", "spatial"}
    e98 = s[s.eval_set == "E98"]
    fitted = e98[e98.model != "raw"]
    assert fitted.mae_km.between(10, 300).all()
    # Ptolemy's raw coordinates are the reference: about 1200 km off, far worse than any fitted map
    assert (e98[e98.model == "raw"].mae_km > 5 * fitted.mae_km.max()).all()
    assert (e98.r2_km <= 1).all()


def test_best_and_baseline():
    best = read_json(OUT / "reports" / "best.json")
    assert {"best", "baseline", "rule"} <= set(best)
    s = pd.read_csv(OUT / "reports" / "summary.csv")
    e = s[(s.eval_set == "E98") & (s.split == "spatial")]

    def mae(key):
        m = e
        for k, v in key.items():
            m = m[m[k] == v]
        return float(m.mae_km.iloc[0])

    assert mae(best["best"]) <= mae(best["baseline"]) + 1e-9


def test_confidence_is_calibrated():
    m = read_json(OUT / "reports" / "confidence" / "metrics.json")
    for split in ("random", "spatial"):
        assert 0.65 <= m[split]["coverage_80"] <= 0.95
        assert 0.80 <= m[split]["coverage_90"] <= 0.99
    city = pd.read_csv(OUT / "reports" / "confidence" / "city_confidence.csv")
    assert set(city.confidence_level) <= {"alta", "media", "baja"}


def test_figures_exist():
    names = [
        "1_the_problem",
        "2_the_correction",
        "3_ptolemy_grid",
        "4_how_good",
        "5_experiment_matrix",
        "6_calibration",
        "7_confidence_map",
    ]
    for n in names:
        assert (OUT / "figures" / f"{n}.png").stat().st_size > 10_000
