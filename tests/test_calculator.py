"""Calculator: angles, UTM, province rule, exported bundle and JavaScript vs Python."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import site_prior
from src.calculator import Calculator, from_km, haversine_km, parse_angle, to_km
from src.export_calculator import compare, method_record, places_table
from src.fit_final import fit_final
from src.model import LinearMap, ProvinceLinear
from tests.helpers import synthetic_places

CALC_DIR = Path("calculator")
BUNDLE = CALC_DIR / "models.json"
needs_bundle = pytest.mark.skipif(not BUNDLE.exists(), reason="run `dvc repro export_calculator`")


# ----------------------------------------------------------------------------- angles
def test_parse_angle_cases():
    for text, value in json.loads((CALC_DIR / "parse_cases.json").read_text()):
        if value is None:
            with pytest.raises(ValueError):
                parse_angle(text)
        else:
            assert parse_angle(text) == pytest.approx(value, abs=1e-12), text


# ----------------------------------------------------------------------------- UTM 30N
def test_utm_matches_pyproj_and_round_trips():
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(35.8, 44.2, 500), rng.uniform(-10, 4.5, 500)
    np.testing.assert_allclose(to_km(lat, lon), site_prior.to_km(lat, lon), atol=1e-7)  # 0.1 mm
    la, lo = from_km(to_km(lat, lon))
    np.testing.assert_allclose(la, lat, atol=1e-10)
    np.testing.assert_allclose(lo, lon, atol=1e-10)


# ----------------------------------------------------------------------------- synthetic bundle
def _synthetic_calculator():
    df = synthetic_places(90, noise_deg=0.1)
    # provinces as bands of longitude, so that the nearest-places rule can find them
    df["province"] = np.select(
        [df.Ptolemy_Lon < 8, df.Ptolemy_Lon < 13], ["Lusitania", "Baetica"], "Tarraconensis"
    )
    params = {
        "random_seed": 42,
        "cv": {"inner_folds": 5},
        "data_variants": {"d1_241": {"subset": "all"}},
        "models": {
            "linear": {"kind": "linear"},
            "pooled": {"kind": "province_linear", "alpha": 20.0, "min_places": 6},
        },
        "uncertainty": {"levels": [0.8, 0.9]},
    }
    cards, methods, refs = {}, [], {}
    for mid, model, cls in (("a", "linear", LinearMap), ("b", "pooled", ProvinceLinear)):
        cell = {"data": "d1_241", "model": model, "post": "none"}
        loo = [
            (cls() if cls is LinearMap else cls(20.0)).fit(df.drop(index=i)).to_dict()
            for i in df.index
        ]
        card = fit_final(df, cell, params, loo)
        cards[mid] = card
        methods.append(method_record(mid, mid, cell, card, {}))
        ref = card["uncertainty"]["ref"]
        refs[methods[-1]["ref"]] = {
            "lat": ref["Ptolemy_Lat"],
            "lon": ref["Ptolemy_Lon"],
            "err": card["uncertainty"]["ref_err"],
        }
    models = {
        "methods": methods,
        "refs": refs,
        "places": places_table(df, {}),
        "province_rule": {"k": 5},
        "raster": None,
    }
    return df, cards, Calculator(models)


def test_calculator_matches_inference_model_and_rule():
    df, cards, calc = _synthetic_calculator()
    out = compare(df, cards, calc)
    for stat in out["metrics"]["methods"].values():
        assert stat["map_max_dev_km"] < 1e-6
        assert stat["radius_90_max_dev_km"] < 0.01
        assert stat["level_mismatch"] == 0
    assert out["metrics"]["province_rule_loo_accuracy"] > 0.8
    assert out["reference"]["places"] == list(df.City)
    # a point on top of a known place gets its province when that place is not excluded
    assert (calc.assign_province(df.Ptolemy_Lat, df.Ptolemy_Lon) == df.province).mean() > 0.9


def test_predict_one_accepts_notations():
    _, _, calc = _synthetic_calculator()
    a = calc.predict_one("7½", "40 1/3", ["a", "b"])
    b = calc.predict_one(7.5, 40 + 1 / 3, ["a", "b"])
    pd.testing.assert_frame_equal(a, b)
    assert set(a.method) == {"a", "b"}
    assert (a.radius_90 > a.radius_80).all()


# ----------------------------------------------------------------------------- exported bundle
@needs_bundle
def test_bundle_is_small_and_complete():
    models = json.loads(BUNDLE.read_text())
    assert [m["id"] for m in models["methods"]] == ["baseline", "reference", "best"]
    assert len(models["places"]) == 241
    assert sum(f.stat().st_size for f in CALC_DIR.glob("*.json")) < 600_000
    grid = (CALC_DIR / models["raster"]["file"]).read_bytes()
    r = models["raster"]
    assert len(grid) == r["nrows"] * r["ncols"] < 2_000_000
    by_id = {m["id"]: m for m in models["methods"]}
    assert by_id["baseline"]["prior"] is None and by_id["best"]["prior"]["lam"] == 0.5
    assert set(by_id["best"]["provinces"]) == {"Baetica", "Lusitania", "Tarraconensis"}


@needs_bundle
def test_bundle_python_matches_reference_predictions():
    calc = Calculator.load(CALC_DIR)
    ref = json.loads((CALC_DIR / "reference_predictions.json").read_text())
    places = pd.DataFrame(calc.models["places"])
    df = pd.DataFrame(
        {
            "Ptolemy_Lat": places.ptol_lat,
            "Ptolemy_Lon": places.ptol_lon,
            "province": places.province,
            "recension_gap_deg": places.gap,
            "is_original98": places.original,
            "confidence": np.where(places.low_conf, "probable", "curated"),
        }
    )
    assert ref["places"] == list(places.name)
    for mid, r in ref["methods"].items():
        for prior, keys in ((False, ("lat", "lon")), (True, ("lat_prior", "lon_prior"))):
            if keys[0] not in r:
                continue
            p = calc.predict(df, [mid], prior=prior)
            d = haversine_km(p.pred_lat, p.pred_lon, np.array(r[keys[0]]), np.array(r[keys[1]]))
            assert d.max() < 0.01, (mid, prior)
        p = calc.predict(df, [mid], prior=False)
        np.testing.assert_allclose(p.radius_90, r["r90"], atol=1e-5)
        assert list(p.confidence_level) == r["level"]


# ----------------------------------------------------------------------------- JS vs Python
@needs_bundle
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_javascript_reproduces_python_on_all_places():
    js = json.loads(
        subprocess.run(
            ["node", str(CALC_DIR / "check.js")], check=True, capture_output=True, text=True
        ).stdout
    )
    calc = Calculator.load(CALC_DIR)
    ref = json.loads((CALC_DIR / "reference_predictions.json").read_text())
    places = pd.DataFrame(calc.models["places"])
    assert [p["name"] for p in js["places"]] == list(places.name)
    base = pd.DataFrame(
        {
            "Ptolemy_Lat": places.ptol_lat,
            "Ptolemy_Lon": places.ptol_lon,
            "recension_gap_deg": places.gap,
            "is_original98": places.original,
            "confidence": np.where(places.low_conf, "probable", "curated"),
        }
    )
    rule = calc.assign_province(places.ptol_lat, places.ptol_lon, exclude=np.arange(len(places)))
    worst = 0.0
    for mid in calc.methods:
        for variant, prov in (("known", places.province.to_numpy()), ("rule", rule)):
            df = base.assign(province=prov)
            jsr = pd.DataFrame([p["methods"][mid][variant] for p in js["places"]])
            assert list(jsr.province) == list(prov), (mid, variant)
            for prior in (False, True):
                if prior and not calc.methods[mid]["prior"]:
                    continue
                py = calc.predict(df, [mid], prior=prior)
                cols = ("lat", "lon") if prior else ("lat_noprior", "lon_noprior")
                d = haversine_km(py.pred_lat, py.pred_lon, jsr[cols[0]], jsr[cols[1]])
                worst = max(worst, float(d.max()))
                assert d.max() < 0.01, (mid, variant, prior, d.max())
            np.testing.assert_allclose(jsr.radius_80, py.radius_80, atol=1e-6)
            np.testing.assert_allclose(jsr.radius_90, py.radius_90, atol=1e-6)
            assert list(jsr.confidence_level) == list(py.confidence_level)
        # and the committed reference (exact InferenceModel map, no prior)
        jsr = pd.DataFrame([p["methods"][mid]["known"] for p in js["places"]])
        r = ref["methods"][mid]
        d = haversine_km(jsr.lat_noprior, jsr.lon_noprior, np.array(r["lat"]), np.array(r["lon"]))
        assert d.max() < 0.01
    assert worst < 0.01
    for (text, value), (_, got) in zip(
        json.loads((CALC_DIR / "parse_cases.json").read_text()), js["parse"], strict=True
    ):
        assert (got is None) == (value is None), text
        if value is not None:
            assert got == pytest.approx(value, abs=1e-12), text


@needs_bundle
def test_prior_raster_is_close_to_full_prior():
    """Reported at export: the raster prior deviates little from the full-resolution prior."""
    metrics = Path("outputs/calculator/metrics.json")
    if not metrics.exists():
        pytest.skip("run `dvc repro export_calculator`")
    stats = json.loads(metrics.read_text())
    for mid in ("reference", "best"):
        s = stats["methods"][mid]
        assert s["prior_raster_vs_full_mean_km"] < 2.0
        assert abs(s["prior_raster_in_sample_mae_km"] - s["prior_full_in_sample_mae_km"]) < 1.0
    assert stats["province_rule_loo_accuracy"] > 0.85


def test_convert_table_reads_notations_and_reports_errors():
    _, _, calc = _synthetic_calculator()
    table = pd.DataFrame(
        {
            "name": ["x", "y", "z"],
            "ptolemy_lon": ["7½", 8.0, "oops"],
            "ptolemy_lat": ["40", "41 30'", 40],
        }
    )
    out = calc.convert_table(table, methods=["a", "b"])
    assert out.error.tolist() == ["", "", out.error[2]] and "oops" in out.error[2]
    assert out[["a_lat", "a_lon", "b_r90"]].iloc[:2].notna().all().all()
    assert out[["a_lat", "b_lon"]].iloc[2].isna().all()
    one = calc.predict_one("7½", "40", ["a"])
    assert out.a_lat[0] == pytest.approx(one.pred_lat[0])
