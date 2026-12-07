"""Candidate finder, literal inverse and LLM prompt: Python, bundles and JavaScript vs Python."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.calculator import Calculator, haversine_km, parse_angle
from src.candidates import (
    PROMPT_URL_MAX,
    build_prompt,
    ellipse,
    inv2,
    prompt_links,
    ptolemy_text,
    smallest_level,
)
from src.empire.calculator import EmpireCalculator

CALC_DIR = Path("calculator")
BUNDLES = [CALC_DIR / "candidates.json", CALC_DIR / "empire" / "candidates.json"]
needs_bundle = pytest.mark.skipif(
    not all(b.exists() for b in BUNDLES),
    reason="run `dvc repro export_candidates empire_export_candidates`",
)


@pytest.fixture(scope="module")
def calcs() -> dict:
    return {"hispania": Calculator.load(CALC_DIR), "empire": EmpireCalculator.load()}


@pytest.fixture(scope="module")
def js() -> dict:
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    out = subprocess.run(
        ["node", str(CALC_DIR / "check_candidates.js")], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


# ----------------------------------------------------------------------------- formatting
def test_ptolemy_text_round_trips_twelfths():
    for k in range(0, 12 * 70):
        x = k / 12
        assert parse_angle(ptolemy_text(x)) == pytest.approx(x, abs=1e-12), ptolemy_text(x)
    assert ptolemy_text(7.75) == "7½ ¼"
    assert ptolemy_text(40.4167) == "40⅓ 1/12"
    assert ptolemy_text(7.04) == "7"  # rounded to the nearest twelfth
    assert ptolemy_text(-3.5) == "-3½"


def test_ellipse_of_identity_and_rotation():
    e = ellipse(np.eye(2), 2.0, 1.0)
    assert e["pm_lon"] == pytest.approx(2.0) and e["pm_lat"] == pytest.approx(1.0)
    assert e["semi_major"] == pytest.approx(2.0) and e["semi_minor"] == pytest.approx(1.0)
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    e = ellipse(rot, 2.0, 1.0)
    assert e["semi_major"] == pytest.approx(2.0) and abs(e["angle"]) == pytest.approx(90.0)
    a = np.array([[2.0, 0.5], [0.1, 1.5]])
    np.testing.assert_allclose(inv2(a) @ a, np.eye(2), atol=1e-12)


def test_prompt_links_respect_the_length_limit():
    short = prompt_links("hello world")
    assert short["chatgpt"].startswith("https://chatgpt.com/?q=hello%20world")
    assert short["claude"].startswith("https://claude.ai/new?q=")
    assert prompt_links("x" * (PROMPT_URL_MAX + 10)) == {}


# ----------------------------------------------------------------------------- bundles
@needs_bundle
@pytest.mark.parametrize("mode", ["hispania", "empire"])
def test_levels_agree_with_the_circles(calcs, mode):
    for m in calcs[mode].methods.values():
        u = m["uncertainty"]
        assert len(u["cal_q"]) == 99 and np.all(np.diff(u["cal_q"]) >= 0)
        assert u["cal_q"][79] == pytest.approx(u["q"]["0.8"])
        assert u["cal_q"][89] == pytest.approx(u["q"]["0.9"])
        assert smallest_level(np.array([u["q"]["0.8"]]), u["cal_q"])[0] == pytest.approx(0.8)
        assert np.isnan(smallest_level(np.array([u["cal_q"][-1] * 1.01]), u["cal_q"])[0])


@needs_bundle
@pytest.mark.parametrize("mode", ["hispania", "empire"])
def test_catalogue_has_unidentified_entries_and_known_places(calcs, mode):
    calc = calcs[mode]
    e = calc.catalogue.entries
    assert (~e.identified).sum() > 200
    known = e.known[e.known >= 0]
    assert known.is_unique and set(known) == set(range(len(calc.places)))
    assert e.catalogue_id.is_unique
    for mid in calc.methods:
        p = calc.catalogue.pred[mid]
        assert np.isfinite(p["lat"]).all() and (p["s"] > 0).all()


@needs_bundle
@pytest.mark.parametrize("mode", ["hispania", "empire"])
def test_finder_ranks_by_normalised_distance(calcs, mode):
    calc = calcs[mode]
    p = calc.places.iloc[0]
    c = calc.find_candidates(p.lat, p.lon, "best", n=25, types="all")
    assert (np.diff(c.distance_km / (c.radius_90)) >= -1e-12).all()
    assert c["rank"].tolist() == list(range(1, 26))
    lv = c.level.fillna(1.0).to_numpy()
    assert (np.diff(lv) >= -1e-12).all()
    assert (c.in80 <= c.in90).all()
    assert ((c.distance_km <= c.radius_90 + 1e-6) == c.in90).all()
    sites = calc.find_candidates(p.lat, p.lon, "best", n=25)
    assert sites.feature_type.isin(["city", "port"]).all()


@needs_bundle
@pytest.mark.parametrize("mode", ["hispania", "empire"])
def test_inverse_undoes_the_affine_map(calcs, mode):
    """inverse(forward(x)) == x for every known place and method (affine part, no prior)."""
    calc = calcs[mode]
    pl = calc.places
    for mid, m in calc.methods.items():
        if mode == "empire":
            fwd = calc._map(
                m, pl.ptol_lat.to_numpy(), pl.ptol_lon.to_numpy(),
                pl.region.to_numpy(object), pl.province.to_numpy(object),
            )  # fmt: skip
        else:
            fwd = calc._map(
                m, pl.ptol_lat.to_numpy(), pl.ptol_lon.to_numpy(), pl.province.to_numpy()
            )
        for i in range(0, len(pl), 1 if mode == "hispania" else 9):
            r = calc.inverse(fwd[i, 0], fwd[i, 1], [mid], province=pl.province.iloc[i]).iloc[0]
            assert r.ptol_lon == pytest.approx(pl.ptol_lon.iloc[i], abs=1e-8)
            assert r.ptol_lat == pytest.approx(pl.ptol_lat.iloc[i], abs=1e-8)
            assert r.pm_lon > 0 and r.pm_lat > 0 and r.semi_major >= r.semi_minor


@needs_bundle
def test_empire_inverse_flags_regions_that_are_not_modelled(calcs):
    calc = calcs["empire"]
    inv = calc.inverse(28.0, 80.0)  # northern India
    assert not inv.modelled.any() and "ptol_lon" not in inv
    ctx = calc.prompt_context(modern=(28.0, 80.0))
    assert ctx["modern"]["not_modelled"] and "candidates" not in ctx["modern"]


@needs_bundle
@pytest.mark.parametrize("mode", ["hispania", "empire"])
def test_validation_metrics(mode):
    sub = "" if mode == "hispania" else "empire/"
    m = json.loads(Path(f"outputs/{sub}calculator/candidates/metrics.json").read_text())
    best = m["methods"]["best"]["sites"]
    assert best["top1"] <= best["top5"] <= best["top10"] <= 1
    assert best["top10"] > 10 * 10 / best["pool_median"]  # far better than chance
    assert 0.70 <= best["true_entry_in80"] <= 0.92 and 0.82 <= best["true_entry_in90"] <= 0.98
    assert 0.8 <= m["rule_modern_loo_accuracy"] <= 1.0


@needs_bundle
def test_prompt_is_self_contained(calcs):
    calc = calcs["hispania"]
    text = calc.llm_prompt(ptolemy=(9.5, 39.9167), modern=(39.857, -4.024), question="Q?")
    for must in (
        "Rely ONLY on the data in this prompt",
        "Do not invent identifications",
        "what the researcher should verify",
        "doi:10.5281/zenodo.3585758",
        "https://pleiades.stoa.org/places/",
        "Result 2: candidate Ptolemy entries",
        "Result 3: literal inverse",
    ):
        assert must in text
    assert text.endswith("## Question\nQ?")
    assert build_prompt(calc.prompt_context(ptolemy=(9.5, 39.9167))).count("## Result") == 1


# ----------------------------------------------------------------------------- JS vs Python
@needs_bundle
@pytest.mark.parametrize("mode", ["hispania", "empire"])
def test_js_recomputes_the_stored_predictions(calcs, js, mode):
    calc = calcs[mode]
    for mid, p in calc.catalogue.pred.items():
        j = js[mode]["pred"][mid]
        d = haversine_km(p["lat"], p["lon"], np.asarray(j["lat"]), np.asarray(j["lon"]))
        # stored with 4 decimals (~11 m); with the prior a point on a raster cell edge can land in
        # the neighbouring cell in one language, which moves the posterior mean a little
        assert (d < 0.02).mean() > 0.995 and d.max() < 1.0, (mid, float(d.max()))
        # radii: equidistant neighbours (Ptolemy's grid of twelfths) can be ordered differently by
        # the two float paths, which changes a handful of radii (as for the known places); the
        # finder itself reads the stored scale in both languages
        bad = np.abs(np.asarray(j["s"]) - p["s"]) > 6e-5
        assert bad.mean() < 0.01, (mid, int(bad.sum()))


@needs_bundle
@pytest.mark.parametrize("mode", ["hispania", "empire"])
def test_js_finder_matches_python(calcs, js, mode):
    calc = calcs[mode]
    for q in js[mode]["finder"]:
        p = calc.places.iloc[q["place"]]
        c = calc.find_candidates(p.lat, p.lon, q["method"], 10, q["types"])
        assert c["index"].tolist() == [r[0] for r in q["rows"]]
        np.testing.assert_allclose(c.distance_km, [r[1] for r in q["rows"]], atol=1e-6)
        lv = [None if np.isnan(x) else x for x in c.level]
        assert lv == [r[2] for r in q["rows"]]


@needs_bundle
@pytest.mark.parametrize("mode", ["hispania", "empire"])
def test_js_inverse_matches_python(calcs, js, mode):
    calc = calcs[mode]
    step = 7 if mode == "empire" else 1
    for k, rows in enumerate(js[mode]["inverse"]):
        p = calc.places.iloc[k * step]
        py = calc.inverse(p.lat, p.lon).to_dict("records")
        for a, b in zip(py, rows, strict=True):
            assert a["province"] == b["province"] and a["modelled"] == b["modelled"]
            if a["modelled"]:
                for key in ("ptol_lon", "ptol_lat", "pm_lon", "pm_lat", "semi_major"):
                    assert a[key] == pytest.approx(b[key], abs=1e-7), key
    for i, rec in enumerate(js[mode]["roundtrip"]):
        p = calc.places.iloc[i]
        for xy in rec.values():
            assert xy[0] == pytest.approx(p.ptol_lon, abs=1e-8)
            assert xy[1] == pytest.approx(p.ptol_lat, abs=1e-8)


@needs_bundle
@pytest.mark.parametrize("mode", ["hispania", "empire"])
def test_js_prompt_is_identical(calcs, js, mode):
    calc = calcs[mode]
    for q, text in zip(js["queries"][mode], js[mode]["prompts"], strict=True):
        py = calc.llm_prompt(
            ptolemy=tuple(q["ptolemy"]) if "ptolemy" in q else None,
            modern=tuple(q["modern"]) if "modern" in q else None,
            methods=q.get("methods"),
            prior=q.get("prior", True),
            name=q.get("name", ""),
            n=q.get("n", 10),
            types=q.get("types", "sites"),
        )
        assert py == text
        assert "Journal of Cultural Heritage" in text  # the citation of the JCH paper
        assert "Archaeological Science" not in text


def test_js_fractions_match_python(js):
    for x, text in js["fractions"]:
        assert ptolemy_text(x) == text


@needs_bundle
def test_rank_csv_has_every_known_place():
    r = pd.read_csv("outputs/calculator/candidates/ranks.csv")
    assert set(r.method) == {"baseline", "reference", "best"}
    assert r[(r.method == "best") & (r.space == "all")].place.nunique() == 241
