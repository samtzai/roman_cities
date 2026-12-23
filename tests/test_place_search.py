"""Modern-place search of the calculator: modern_places.json, accent-insensitive local search,
in-sample detection per method (calculator/search.js, checked with Node)."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CALC = ROOT / "calculator"
sys.path.insert(0, str(ROOT / "scripts"))
import build_modern_places as bmp  # noqa: E402

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


@pytest.fixture(scope="module")
def modern() -> dict:
    return {
        k: json.loads((CALC / f).read_text(encoding="utf-8"))
        for k, f in (("hispania", "modern_places.json"), ("empire", "empire/modern_places.json"))
    }


@pytest.fixture(scope="module")
def js() -> dict:
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    out = subprocess.run(
        ["node", str(CALC / "check_search.js")], check=True, capture_output=True, text=True
    )
    return json.loads(out.stdout)


def test_modern_places_files_are_current(modern):
    """The committed files are what the builder writes from the catalogue and the bundles."""
    for path, text in bmp.outputs().items():
        assert path.read_text(encoding="utf-8") == text


def test_modern_places_known_order(modern):
    hisp = json.loads((CALC / "models.json").read_text(encoding="utf-8"))["places"]
    emp = json.loads((CALC / "empire" / "models.json").read_text(encoding="utf-8"))["places"]
    h, e = modern["hispania"], modern["empire"]
    assert len(h["known"]) == len(hisp) and len(e["known"]) == len(emp)
    names = [p["name"] for p in hisp]
    assert h["known"][names.index("Lucus Augusti")] == "Lugo"
    assert h["known"][names.index("Augusta Emerita")] == "Mérida"
    assert len(h["extra"]) == 3 and e["extra"] == []
    cands = json.loads((CALC / "candidates.json").read_text(encoding="utf-8"))["entries"]
    assert all(cands["known"][i] < 0 and cands["ident"][i] >= 0 for i, _ in h["extra"])


def test_bundles_stay_small():
    assert sum(f.stat().st_size for f in CALC.glob("*.json")) < 600_000
    assert sum(f.stat().st_size for f in (CALC / "empire").glob("*.json")) < 3_000_000


def test_german_modern_names_translated():
    assert bmp.english("Guadiana-Mündung") == "Guadiana mouth"
    assert bmp.english("bei Puerto de Santa Maria") == "near Puerto de Santa Maria"
    assert bmp.english("Kap Tainaron") == "Cape Tainaron"
    assert bmp.english("Golf von Suez") == "Gulf of Suez"
    assert bmp.english("Ephesus bzw. Selçuk") == "Ephesus / Selçuk"
    assert bmp.english("Lugo") == "Lugo"


@needs_node
def test_local_search_ignores_case_and_accents(js):
    s = js["search"]
    assert js["fold"] == ["merida", "almunecar", "lugo"]
    assert s["lugo_h98"] == ["Lugo — Lucus Augusti"]
    assert s["LUGO_h241"] == s["lugo_h98"] == s["lugo_empire"]
    assert s["merida"] == s["Merida_accent"] == ["Mérida — Augusta Emerita"]
    assert s["emerita"] == ["Mérida — Augusta Emerita"]
    assert set(s["lucus"]) == {"Lugo — Lucus Augusti", "La Castañera — Lucus Asturum"}
    assert s["empty"] == [] and s["ourense"] == []


@needs_node
def test_training_sets_per_method(js):
    t = js["training"]
    # h98: the paper method and the baseline are fitted on the 98 cities, the other two on the 241
    assert (t["h98_paper1"], t["h98_baseline"], t["h98_reference"], t["h98_best"]) == (
        98,
        98,
        241,
        241,
    )
    # h241: the paper method is refitted on the 241; the baseline stays the 98-city map
    assert (t["h241_paper1"], t["h241_baseline"], t["h241_reference"], t["h241_best"]) == (
        241,
        98,
        241,
        241,
    )
    # Empire: the paper method per region (Gaul, 134), the other models on all 2,187 places
    assert (t["empire_paper1_EU03"], t["empire_baseline_EU03"], t["empire_best_EU03"]) == (
        134,
        2187,
        2187,
    )


@needs_node
def test_in_sample_per_method(js):
    r = js["insample"]
    assert r["h98_lugo"]["hit"] == "Lucus Augusti"
    assert all(r["h98_lugo"][m]["inSample"] for m in ("paper1", "baseline", "reference", "best"))
    # Suel (Fuengirola) is one of the 143 added places: not used by the 98-city fits
    suel = r["h98_suel"]
    assert suel["hit"] == "Suel"
    assert not suel["paper1"]["inSample"] and not suel["baseline"]["inSample"]
    assert suel["reference"]["inSample"] and suel["best"]["inSample"]
    s241 = r["h241_suel"]
    assert s241["paper1"]["inSample"] and not s241["baseline"]["inSample"]
    emp = r["empire_lugo"]
    assert emp["paper1"] == {"inSample": True, "n": 249, "region": "EU02"}
    assert emp["best"]["n"] == 2187
    assert r["h98_lugo_3km"]["paper1"]["inSample"]
    assert r["h98_lugo_8km"]["hit"] is None and not r["h98_lugo_8km"]["paper1"]["inSample"]


def test_page_loads_the_search():
    html = (CALC / "index.html").read_text(encoding="utf-8")
    assert 'src="search.js"' in html and 'id="placeSearch"' in html and 'id="inSample"' in html
    assert "OpenStreetMap contributors" in html
