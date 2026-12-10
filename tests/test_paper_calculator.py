"""The paper method in the calculator: the bundle reproduces the paper; JavaScript vs Python."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.candidates import CandidateCatalogue, build_prompt
from src.paper_calculator import PaperModel, paper_find, paper_numbers

CALC_DIR = Path("calculator")
BUNDLES = {"hispania": CALC_DIR / "paper_models.json",
           "empire": CALC_DIR / "empire" / "paper_models.json"}  # fmt: skip
PAPER_DIR = Path("outputs/paper")
needs_bundle = pytest.mark.skipif(
    not all(b.exists() for b in BUNDLES.values()),
    reason="run `dvc repro export_paper_calculator empire_export_paper_calculator`",
)
MODE_KIND = {"h98": "hispania", "h241": "hispania", "empire": "empire"}


def _bundle(kind: str) -> dict:
    return json.loads(BUNDLES[kind].read_text("utf-8"))


@pytest.fixture(scope="module")
def bundles() -> dict:
    return {k: _bundle(k) for k in BUNDLES}


@pytest.fixture(scope="module")
def known() -> dict:
    """Known places of models.json per kind (the order of ``place_index``)."""
    out = {}
    for kind, d in (("hispania", CALC_DIR), ("empire", CALC_DIR / "empire")):
        out[kind] = pd.DataFrame(json.loads((d / "models.json").read_text("utf-8"))["places"])
    return out


@pytest.fixture(scope="module")
def catalogues() -> dict:
    return {kind: CandidateCatalogue(json.loads((d / "candidates.json").read_text("utf-8"))).entries
            for kind, d in (("hispania", CALC_DIR), ("empire", CALC_DIR / "empire"))}  # fmt: skip


@pytest.fixture(scope="module")
def js() -> dict:
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    out = subprocess.run(["node", str(CALC_DIR / "check_paper.js")], capture_output=True,
                         text=True, check=True)  # fmt: skip
    return json.loads(out.stdout)


def _areas(bundles: dict, mode: str) -> dict[str, PaperModel]:
    b = bundles[MODE_KIND[mode]]
    keys = [mode] if mode != "empire" else list(b["areas"])
    return {k: PaperModel(b["areas"][k], b["method"]) for k in keys}


# ----------------------------------------------------------------------------- the bundle
@needs_bundle
def test_h98_is_the_paper_fit(bundles):
    """The refit of the 98 in the export gives the numbers of the paper stages."""
    h98 = bundles["hispania"]["areas"]["h98"]
    assert h98["validated"] and not bundles["hispania"]["areas"]["h241"]["validated"]
    diff = json.loads(Path("outputs/calculator/paper/metrics.json").read_text())["h98"]
    assert max(diff["refit_minus_paper"].values()) < 1e-3  # km / fractions / sigma units
    paper = paper_numbers(PAPER_DIR)
    m1 = h98["models"]["1"]["metrics"]
    assert m1["loo_mae_km"] == pytest.approx(paper["1"]["loo_mae_km"], abs=1e-3)
    assert round(m1["loo_mae_km"], 1) == 68.1 and m1["n_zones"] == paper["1"]["n_zones"]
    assert h98["kriging"]["metrics"]["loo_mae_km_at_site"] == pytest.approx(61.0, abs=0.05)


@needs_bundle
def test_every_area_has_the_three_orders_and_kriging(bundles):
    for kind, b in bundles.items():
        assert b["method"]["k_local"] == 25 and b["method"]["conformal_level"] == 0.95
        assert b["method"]["inner_level"] == 0.68
        for key, a in b["areas"].items():
            assert set(a["models"]) == {"1", "2", "3"}, (kind, key)
            for d, m in a["models"].items():
                mt = m["metrics"]
                assert 0 < mt["loo_mae_km"] < 400 and 0 < mt["block_mae_km"] < 1000, (key, d)
                assert 0.85 <= mt["cov_95"] <= 1.0, (key, d, mt["cov_95"])
                assert 0.5 <= mt["cov_68"] <= 0.85, (key, d, mt["cov_68"])
                assert mt["q68"] < mt["q95"] and m["q68"] == mt["q68"], (key, d)
                assert len(m["zones"]) == mt["n_zones"] > 0
            assert a["kriging"]["metrics"]["loo_mae_km"] > 0
    assert len(bundles["empire"]["areas"]) == 13


@needs_bundle
def test_other_models_have_block_errors(bundles):
    """The circle methods under 'Other models' carry the spatial-block error of cv_spatial."""
    models = json.loads((CALC_DIR / "models.json").read_text())
    other = bundles["hispania"]["other_models"]
    assert set(other) == {m["id"] for m in models["methods"]}
    for m in models["methods"]:
        o = other[m["id"]]
        assert o["loo_mae_km"] == m["loo_metrics"]["mae_km"]
        assert 0 < o["block_mae_km"] < 200 and o["n_blocks"] >= 10


@needs_bundle
def test_reference_predictions_of_the_paper(bundles, known):
    """Python mirror vs the paper's zone nodes and city table (stage paper_ellipse_maps)."""
    pm = _areas(bundles, "h98")["h98"]
    z = pd.read_csv(PAPER_DIR / "ellipse_maps/zones.csv")
    for d, g in z.groupby("degree"):
        pr = pm.predict(int(d), g.ptol_lat.to_numpy(), g.ptol_lon.to_numpy())
        # the paper reads places98.csv, the bundle the same fit: equal to rounding (~1e-6 relative)
        np.testing.assert_allclose(pr["lat"], g.lat, atol=1e-7)
        np.testing.assert_allclose(pr["lon"], g.lon, atol=1e-7)
        np.testing.assert_allclose(pr["sigma"][:, 0, 0], g.s_ee, rtol=1e-6)
        np.testing.assert_allclose(pr["sigma"][:, 0, 1], g.s_en, rtol=1e-6, atol=1e-4)
        np.testing.assert_allclose(pr["a_km"], g.a_km, rtol=1e-6)
        np.testing.assert_allclose(pr["b_km"], g.b_km, rtol=1e-6)
        np.testing.assert_allclose(pr["q95"], g.q95, rtol=1e-6)
        np.testing.assert_allclose(pr["q68"], g.q68, rtol=1e-6)


# ----------------------------------------------------------------------------- JS vs paper
@needs_bundle
def test_js_validation_reproduces_the_paper(js, bundles):
    """calc.js refits the 98 from the published places and gets the paper's numbers."""
    paper = paper_numbers(PAPER_DIR)
    v = js["h98"]["areas"]["h98"]["validate"]
    h98 = bundles["hispania"]["areas"]["h98"]
    for d in ("1", "2", "3"):
        np.testing.assert_allclose(v[d]["coef"], h98["models"][d]["coef"], atol=2e-4)
        assert v[d]["loo_mae_km"] == pytest.approx(paper[d]["loo_mae_km"], abs=0.05)
        assert v[d]["cov_1sigma"] == pytest.approx(paper[d]["cov_1sigma"], abs=1e-9)
        assert v[d]["q95"] == pytest.approx(paper[d]["q95"], abs=2e-3)
        assert v[d]["q68"] == pytest.approx(paper[d]["q68"], abs=2e-3)
        np.testing.assert_allclose(v[d]["axes_km"][:2], paper[d]["axes_km"][:2], atol=0.05)
    assert v["1"]["cov_95"] == pytest.approx(paper["1"]["cov_95"], abs=1e-9)
    assert v["1"]["cov_68"] == pytest.approx(paper["1"]["cov_68"], abs=1e-9)
    assert round(100 * v["1"]["cov_68"], 1) == 68.4 and round(paper["1"]["q68"], 2) == 1.58


@needs_bundle
def test_js_reference_predictions(js):
    z = pd.read_csv(PAPER_DIR / "ellipse_maps/zones.csv")
    j = np.asarray(js["h98"]["zones"], float)
    assert len(j) == len(z)
    np.testing.assert_allclose(j[:, 1], z.lat, atol=1e-7)
    np.testing.assert_allclose(j[:, 2], z.lon, atol=1e-7)
    np.testing.assert_allclose(j[:, 3:6], z[["s_ee", "s_en", "s_nn"]], rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(j[:, 6:8], z[["a_km", "b_km"]], rtol=1e-6)
    np.testing.assert_allclose(j[:, 9], z.q95, rtol=1e-6)
    np.testing.assert_allclose(j[:, 10], z.q68, rtol=1e-6)
    # the paper's city table holds the leave-one-out predictions: those exported in the bundle
    c = pd.read_csv(PAPER_DIR / "ellipse_maps/cities.csv")
    h98 = json.loads(BUNDLES["hispania"].read_text("utf-8"))["areas"]["h98"]
    for d, g in c.groupby("degree"):
        loo = np.asarray(h98["models"][str(d)]["loo"], float)
        np.testing.assert_allclose(loo[:, 0], g.pred_lat, atol=1e-5)
        np.testing.assert_allclose(loo[:, 1], g.pred_lon, atol=1e-5)


@needs_bundle
def test_js_reproduces_the_identification_example(js):
    """The calculator gives the paper's Table 3 (Laminium and Intercatia): same prediction,
    1-sigma axes, q68, q95, d, P and the 68 % / 95 % flags."""
    m = json.loads((PAPER_DIR / "identification/metrics.json").read_text())
    rows = js["h98"]["identification"]
    assert {r["city"] for r in rows} == {"Laminium", "Intercatia"}
    for r in rows:
        p = m["places"][r["city"]]
        np.testing.assert_allclose(
            [r["pred_lat"], r["pred_lon"]], [p["pred_lat"], p["pred_lon"]], atol=1e-7
        )
        np.testing.assert_allclose(
            [r["a_km"], r["b_km"], r["q68"], r["q95"]],
            [p["a_km"], p["b_km"], p["q68"], p["q95"]],
            rtol=1e-6,
        )
        c = next(c for c in m["candidates"]
                 if c["city"] == r["city"] and c["candidate"] == r["candidate"])  # fmt: skip
        np.testing.assert_allclose([r["d_sigma"], r["P"]], [c["d_sigma"], c["P"]], rtol=1e-6)
        assert r["in_68"] == c["in_68"] and r["in_95"] == c["in_95"]


@needs_bundle
@pytest.mark.parametrize("mode", ["h98", "h241", "empire"])
def test_js_predictions_match_python(js, bundles, known, mode):
    kp = known[MODE_KIND[mode]]
    for key, pm in _areas(bundles, mode).items():
        pl = kp.iloc[pm.rec["place_index"]]
        jr = js[mode]["areas"][key]["pred"]
        for d in ("1", "2", "3", "kriging"):
            pr = pm.predict(1 if d == "kriging" else int(d), pl.ptol_lat.to_numpy(),
                            pl.ptol_lon.to_numpy(), kriging=d == "kriging")  # fmt: skip
            j = np.asarray(jr[d], float)
            np.testing.assert_allclose(j[:, 0], pr["lat"], atol=1e-9, err_msg=f"{key} {d}")
            np.testing.assert_allclose(j[:, 1], pr["lon"], atol=1e-9, err_msg=f"{key} {d}")
            s = pr["sigma"]
            np.testing.assert_allclose(j[:, 2:], np.c_[s[:, 0, 0], s[:, 0, 1], s[:, 1, 1]],
                                       rtol=1e-8, atol=1e-6, err_msg=f"{key} {d}")  # fmt: skip


@needs_bundle
@pytest.mark.parametrize("mode", ["h98", "h241", "empire"])
def test_js_finder_matches_python(js, bundles, catalogues, mode):
    cat = catalogues[MODE_KIND[mode]]
    areas = _areas(bundles, mode)
    for q in js[mode]["finder"]:
        py = paper_find(areas, cat, q["lat"], q["lon"], int(q["method"][-1]), 10, "sites",
                        q["kriging"], None if mode == "empire" else mode)  # fmt: skip
        rows = np.asarray([r[:4] for r in q["rows"]], float)
        assert py["index"].tolist() == [int(r[0]) for r in q["rows"]]
        np.testing.assert_allclose(py.d_sigma, rows[:, 1], rtol=1e-8)
        np.testing.assert_allclose(py.P, rows[:, 2], rtol=1e-7, atol=1e-12)
        np.testing.assert_allclose(py.distance_km, rows[:, 3], atol=1e-6)
        assert py.in95.tolist() == [r[4] for r in q["rows"]]
        assert py.in68.tolist() == [r[5] for r in q["rows"]]


@needs_bundle
@pytest.mark.parametrize("mode", ["h98", "h241", "empire"])
def test_js_inverse_round_trip(js, known, bundles, mode):
    kp = known[MODE_KIND[mode]]
    n_all = n_conv = 0
    for key, rec in js[mode]["areas"].items():
        idx = bundles[MODE_KIND[mode]]["areas"][key]["place_index"]
        # order 1 is always invertible; a fold of an order-3 map may have no inverse (flagged)
        assert all(r["converged"] for r in rec["inverse"] if r["degree"] == 1)
        n_all += len(rec["inverse"])
        n_conv += sum(r["converged"] for r in rec["inverse"])
        for r in (r for r in rec["inverse"] if r["converged"]):
            p = kp.iloc[idx[r["place"]]]
            assert r["back"][0] == pytest.approx(p.lat, abs=1e-7)
            assert r["back"][1] == pytest.approx(p.lon, abs=1e-7)
            assert 0 < r["pm_lon"] < np.inf and 0 < r["pm_lat"] < np.inf
            if r["degree"] == 1:  # near a fold of order 3 the region carried back can be huge
                assert r["pm_lon"] < 30 and r["pm_lat"] < 30  # EU01: about 11° in longitude
    assert n_conv >= 0.95 * n_all, (n_conv, n_all)


@needs_bundle
@pytest.mark.parametrize("mode", ["h98", "h241", "empire"])
def test_js_prompt_matches_python(js, mode):
    for ctx, text in zip(js[mode]["contexts"], js[mode]["prompts"], strict=True):
        assert build_prompt(ctx) == text
        assert "Journal of Cultural Heritage" in text and "68 % conformal region" in text
        assert "1-sigma ellipse" not in text
        assert ("validated in the paper" in text) == (mode == "h98")
