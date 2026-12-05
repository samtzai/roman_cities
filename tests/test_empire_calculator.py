"""Empire calculator: projection, region rule, synthetic bundle, exported bundle, JS vs Python."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.empire.calculator import EmpireCalculator, haversine_km, laea_forward, laea_inverse
from src.empire.export import compare, fit_final, method_record, places_df, places_table
from src.empire.model import average_models, build_model
from src.empire.projection import Laea, region_centres
from tests.helpers_empire import MODELS, synthetic_empire

EMPIRE_DIR = Path("calculator/empire")
BUNDLE = EMPIRE_DIR / "models.json"
needs_bundle = pytest.mark.skipif(not BUNDLE.exists(), reason="run `dvc repro empire_export`")
PARAMS = {
    "random_seed": 42,
    "empire": {"models": MODELS, "uncertainty": {"levels": [0.8, 0.9], "inner_folds": 5}},
}


def test_laea_matches_the_pipeline_projection():
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(25, 55, 200), rng.uniform(-10, 45, 200)
    np.testing.assert_allclose(
        laea_forward(38.0, 20.0, lat, lon), Laea(38.0, 20.0).forward(lat, lon)
    )
    la, lo = laea_inverse(38.0, 20.0, laea_forward(38.0, 20.0, lat, lon))
    np.testing.assert_allclose(la, lat, atol=1e-9)
    np.testing.assert_allclose(lo, lon, atol=1e-9)


# ----------------------------------------------------------------------------- synthetic bundle
def _synthetic():
    df = synthetic_empire(150, noise_deg=0.05)
    centres = region_centres(df)
    methods, refs, units, models_ = [], {}, {}, {}
    for mid, name in (("a", "global"), ("b", "province_pooled")):
        cell = {"model": name, "post": "none"}
        loo = [
            {
                **build_model(MODELS[name], centres).fit(df.drop(index=i)).to_dict(),
                "centres": centres,
            }
            for i in df.index[::5]
        ]
        model, unc, _ = fit_final(df, cell, PARAMS, centres, loo)
        models_[mid], units[mid] = model, unc
        methods.append(method_record(mid, mid, cell, model, unc, {}))
        refs[f"ref_{mid}"] = {
            "lat": unc.ref_.Ptolemy_Lat.tolist(),
            "lon": unc.ref_.Ptolemy_Lon.tolist(),
            "err": unc.ref_err_.tolist(),
        }
    far = [[50.0, 60.0, "R9", "Z", 0], [50.5, 60.5, "R9", "Z", 0], [51.0, 61.0, "R9", "Z", 0]]
    models = {
        "reasons": ["outside the empire", "too few places"],
        "regions": [{"id": r, "centre": list(c)} for r, c in centres.items()],
        "province_region": df.drop_duplicates("province").set_index("province").region_id.to_dict(),
        "rule": {"k": 3},
        "methods": methods,
        "refs": refs,
        "places": places_table(
            df,
            {
                m: pd.DataFrame({"pred_lat": 0.0, "pred_lon": 0.0, "err_km": 0.0}, index=df.City)
                for m in ("a", "b")
            },
        ),
        "not_modelled": far,
        "raster": {"file": "x", "regions": {}},
    }
    return df, models_, units, EmpireCalculator(models, np.zeros(0, np.uint8))


def test_calculator_matches_the_exact_models_and_rule():
    df, models_, units, calc = _synthetic()
    out = compare(df, calc, models_, {}, units)
    for stat in out["metrics"]["methods"].values():
        assert stat["map_max_dev_km"] < 1e-6
        assert stat["radius_90_max_dev_km"] < 0.01
        assert stat["level_mismatch"] == 0
    assert out["metrics"]["rule_loo_accuracy_region"] > 0.9
    # provinces A and B of R1 are interleaved in the Ptolemy frame: only the region is findable
    assert out["metrics"]["rule_loo_accuracy_province"] > 0.5


def test_region_rule_override_and_not_modelled_points():
    df, _, _, calc = _synthetic()
    r = df.iloc[0]
    auto = calc.predict_one(r.Ptolemy_Lon, r.Ptolemy_Lat, ["b"])
    assert auto.region[0] == r.region_id and auto.modelled[0]
    # a point far from every modelled place falls in the not modelled region: no prediction
    far = calc.predict_one(60.2, 50.2, ["a", "b"])
    assert not far.modelled.any() and far.pred_lat.isna().all() and far.region.eq("R9").all()
    # ... unless the user chooses a (modelled) region: then the vote is restricted to it
    forced = calc.predict_one(60.2, 50.2, ["b"], region="R1")
    assert forced.modelled[0] and forced.region[0] == "R1" and np.isfinite(forced.pred_lat[0])
    # a province fixes the region
    p = calc.assign([40.0], [5.0], province="C")
    assert p.region[0] == "R2"


def test_predict_one_accepts_notations_and_table_reports_errors():
    _, _, _, calc = _synthetic()
    a = calc.predict_one("7½", "40 1/3", ["a", "b"])
    b = calc.predict_one(7.5, 40 + 1 / 3, ["a", "b"])
    pd.testing.assert_frame_equal(a, b)
    table = pd.DataFrame(
        {
            "ptolemy_lon": ["7½", 8.0, "oops"],
            "ptolemy_lat": ["40", "41 30'", 40],
            "name": list("xyz"),
        }
    )
    out = calc.convert_table(table, methods=["a", "b"])
    assert "oops" in out.error[2] and out[["a_lat", "b_lon"]].iloc[2].isna().all()
    assert out.a_lat[0] == pytest.approx(calc.predict_one("7½", "40", ["a"]).pred_lat[0])


def test_jackknife_average_is_the_map_of_the_final_model():
    df, models_, _, _ = _synthetic()
    assert models_["b"].global_.shape == (3, 2) and set(models_["b"].regions_) == {"R1", "R2"}
    assert average_models([models_["b"].to_dict() | {"centres": region_centres(df)}]).levels


# ----------------------------------------------------------------------------- exported bundle
@needs_bundle
def test_bundle_is_small_and_complete():
    models = json.loads(BUNDLE.read_text())
    assert [m["id"] for m in models["methods"]] == ["baseline", "reference", "best"]
    assert len(models["places"]) == 2187 and len(models["not_modelled"]) == 241
    assert {r["id"] for r in models["regions"]} == set(models["raster"]["regions"])
    assert len(models["regions"]) == 13
    size = sum(f.stat().st_size for f in EMPIRE_DIR.glob("*.json"))
    grid = (EMPIRE_DIR / models["raster"]["file"]).read_bytes()
    assert size < 3_000_000 and len(grid) < 2_000_000
    last = max(models["raster"]["regions"].values(), key=lambda d: d["offset"])
    assert len(grid) == last["offset"] + last["nrows"] * last["ncols"]
    by_id = {m["id"]: m for m in models["methods"]}
    assert by_id["baseline"]["prior"] is None and by_id["best"]["prior"]["lam"] == 0.5
    assert set(by_id["best"]["prior"]["sigma_km"]) == {r["id"] for r in models["regions"]}
    assert all(e["reason"] for e in models["excluded"])


def _inputs(calc: EmpireCalculator) -> pd.DataFrame:
    p = calc.places
    return pd.DataFrame(
        {
            "Ptolemy_Lat": p.ptol_lat,
            "Ptolemy_Lon": p.ptol_lon,
            "recension_gap_deg": p.gap,
            "confidence": np.where(p.low_conf, "probable", "curated"),
        }
    )


@needs_bundle
def test_bundle_python_matches_reference_predictions():
    calc = EmpireCalculator.load(EMPIRE_DIR)
    ref = json.loads((EMPIRE_DIR / "reference_predictions.json").read_text())
    df = _inputs(calc).assign(region_id=calc.places.region, province=calc.places.province)
    assert ref["places"] == list(calc.places.name)
    for mid, r in ref["methods"].items():
        for prior, keys in ((False, ("lat", "lon")), (True, ("lat_prior", "lon_prior"))):
            if keys[0] not in r:
                continue
            p = calc.predict(df, [mid], prior=prior)
            d = haversine_km(p.pred_lat, p.pred_lon, np.array(r[keys[0]]), np.array(r[keys[1]]))
            assert d.max() < 0.01, (mid, prior)
        p = calc.predict(df, [mid], prior=False)
        np.testing.assert_allclose(p.radius_90, r["r90"], atol=1e-5)


@needs_bundle
def test_exact_prior_and_map_deviations_reported_at_export():
    path = Path("outputs/empire/calculator/metrics.json")
    if not path.exists():
        pytest.skip("run `dvc repro empire_export`")
    s = json.loads(path.read_text())
    for mid in ("reference", "best"):
        st = s["methods"][mid]
        assert st["prior_raster_vs_full_mean_km"] < 3.0
        assert abs(st["prior_raster_in_sample_mae_km"] - st["prior_full_in_sample_mae_km"]) < 1.5
    for st in s["methods"].values():
        # radii: Ptolemy's grid has many places at equal distance; the exact model (cKDTree) and
        # the calculator (lowest index) pick different ones among ties, so a few radii differ
        assert st["map_max_dev_km"] < 1e-6 and st["level_mismatch"] <= 20
        assert st["radius_90_places_dev_above_0.01_km"] <= 100
    assert s["rule_loo_accuracy_region"] > 0.9


# ----------------------------------------------------------------------------- JS vs Python
@needs_bundle
@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
def test_javascript_reproduces_python_on_all_empire_places():
    js = json.loads(
        subprocess.run(
            ["node", "calculator/check_empire.js"], check=True, capture_output=True, text=True
        ).stdout
    )
    calc = EmpireCalculator.load(EMPIRE_DIR)
    places = calc.places
    assert [p["name"] for p in js["places"]] == list(places.name)
    base = _inputs(calc)
    idx = np.arange(len(places))
    worst = 0.0
    for mid in calc.methods:
        for variant in ("known", "rule", "region"):
            if variant == "known":
                py = calc.predict(
                    base.assign(region_id=places.region, province=places.province), [mid]
                )
                py_np = calc.predict(
                    base.assign(region_id=places.region, province=places.province), [mid], False
                )
            else:
                df = base.assign(region_id=places.region) if variant == "region" else base
                py = calc.predict(df, [mid], True, exclude=idx)
                py_np = calc.predict(df, [mid], False, exclude=idx)
            jsr = pd.DataFrame([p["methods"][mid][variant] for p in js["places"]])
            assert list(jsr.region) == list(py.region), (mid, variant)
            assert list(jsr.province) == list(py.province), (mid, variant)
            assert list(jsr.modelled) == list(py.modelled)
            ok = py.modelled.to_numpy()
            for a, b, cols in (
                (py, jsr, ("lat", "lon")),
                (py_np, jsr, ("lat_noprior", "lon_noprior")),
            ):
                d = haversine_km(a.pred_lat[ok], a.pred_lon[ok], b[cols[0]][ok], b[cols[1]][ok])
                worst = max(worst, float(d.max()))
                assert d.max() < 0.01, (mid, variant, cols, d.max())
            np.testing.assert_allclose(jsr.radius_80[ok], py.radius_80[ok], atol=1e-6)
            np.testing.assert_allclose(jsr.radius_90[ok], py.radius_90[ok], atol=1e-6)
            assert list(jsr.confidence_level[ok]) == list(py.confidence_level[ok])
    assert worst < 0.01
    # places of the regions that are not modelled: the same rule, with the place left out
    n = len(places)
    nm = calc._all.iloc[n:]
    a = calc.assign(
        nm.ptol_lat.to_numpy(), nm.ptol_lon.to_numpy(), exclude=np.arange(n, n + len(nm))
    )
    jsn = pd.DataFrame(js["not_modelled"])
    assert list(jsn.region) == list(a.region) and list(jsn.province) == list(a.province)
    assert list(jsn.modelled) == list(a.why < 0)


@needs_bundle
def test_places_df_is_what_the_calculator_needs():
    cols = set(places_df(synthetic_empire(9)).columns)
    assert cols == {
        "Ptolemy_Lat",
        "Ptolemy_Lon",
        "region_id",
        "province",
        "recension_gap_deg",
        "confidence",
    }
