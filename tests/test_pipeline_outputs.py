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
    assert set(s.split) == {"loo"}
    e98 = s[s.eval_set == "E98"]
    fitted = e98[e98.model != "raw"]
    assert len(fitted) == 2 * 2 * 2  # data x model x post
    assert fitted.mae_km.between(10, 300).all()
    # Ptolemy's raw coordinates are the reference: about 1200 km off, far worse than any fitted map
    assert (e98[e98.model == "raw"].mae_km > 5 * fitted.mae_km.max()).all()
    assert (e98.r2_km <= 1).all()


def test_best_reference_and_baseline():
    best = read_json(OUT / "reports" / "best.json")
    assert {"best", "reference", "baseline", "rule"} <= set(best)
    s = pd.read_csv(OUT / "reports" / "summary.csv")
    e = s[(s.eval_set == "E98") & (s.split == "loo")]

    def mae(key):
        m = e
        for k, v in key.items():
            m = m[m[k] == v]
        return float(m.mae_km.iloc[0])

    assert mae(best["best"]) <= mae(best["baseline"]) + 1e-9
    assert mae(best["best"]) <= mae(best["reference"]) + 1e-9
    assert mae(best["best"]) == e[e.model != "raw"].mae_km.min()


def test_confidence_is_calibrated():
    m = read_json(OUT / "reports" / "confidence" / "metrics.json")
    assert set(m) == {"loo"}
    assert 0.65 <= m["loo"]["coverage_80"] <= 0.95
    assert 0.80 <= m["loo"]["coverage_90"] <= 0.99
    city = pd.read_csv(OUT / "reports" / "confidence" / "city_confidence.csv")
    assert set(city.confidence_level) <= {"alta", "media", "baja"}
    assert {"inside_80", "inside_90", "radius_80", "radius_90"} <= set(city.columns)


def test_final_model_is_the_jackknife_mean():
    card = read_json(OUT / "final" / "model.json")
    assert card["jackknife_maps"] > 100


def test_figures_exist():
    names = ("0_the_data", "1_the_problem", "2_the_correction", "2b_the_grid", "3_how_good")
    for n in (*names, "4_confidence", "4_calibration", "5_residuals"):
        assert (OUT / "figures" / "slides" / f"{n}.png").stat().st_size > 10_000
    for n in (*names, "4_calibration"):  # residuals and the confidence map: slides only
        for ext in ("png", "pdf"):
            assert (OUT / "figures" / "paper" / f"{n}.{ext}").stat().st_size > 10_000
    assert not (OUT / "figures" / "paper" / "5_residuals.png").exists()
    assert not (OUT / "figures" / "paper" / "4_confidence.png").exists()


def test_residual_analysis():
    m = read_json(OUT / "reports" / "residuals" / "metrics.json")
    for name in ("baseline", "best"):
        r = m[name]
        assert r["shift_only_mae_km"] > r["map_mae_km"]
        assert 0 < r["moran_first_bin_p"] <= 1
        assert {"idw_predicted", "idw_true_site"} <= set(r)
