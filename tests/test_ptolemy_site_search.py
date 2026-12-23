"""Ptolemy-site search of the forward tab and training-set membership of a loaded known place
(calculator/search.js, checked with Node through calculator/check_search.js)."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CALC = ROOT / "calculator"


@pytest.fixture(scope="module")
def ptol() -> dict:
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    out = subprocess.run(
        ["node", str(CALC / "check_search.js")], check=True, capture_output=True, text=True
    )
    return json.loads(out.stdout)["ptolemy"]


def test_site_lists_cover_the_catalogue(ptol):
    c = ptol["counts"]
    assert c["h98"] == {"entries": 508, "inMode": 98, "known": 241}
    assert c["h241"] == {"entries": 508, "inMode": 241, "known": 241}
    assert c["empire"] == {"entries": 4081, "inMode": 2187, "known": 2187}
    assert ptol["coords_match_known"]


def test_site_search_by_ancient_modern_and_id(ptol):
    s = ptol["search"]
    assert s["lucus_h98"] == [
        "Lucus Asturum — La Castañera (2.06.28.02) [known place]",
        "Lucus Augusti — Lugo (2.06.24.03) [known place]",
    ] or s["lucus_h98"] == [
        "Lucus Augusti — Lugo (2.06.24.03) [known place]",
        "Lucus Asturum — La Castañera (2.06.28.02) [known place]",
    ]
    assert s["lugo_modern"] == ["Lucus Augusti — Lugo (2.06.24.03) [known place]"]
    assert "Lucus Augusti — Lugo (2.06.24.03) [known place]" in s["id_prefix"]
    assert s["merida_accent"] == ["Augusta Emerita — Mérida (2.05.08.11) [known place]"]
    suel = "Suel — Fuengirola (2.04.07.03) [known place of the 241 (not of the 98)]"
    assert s["suel_h98"] == [suel]
    assert s["nova_augusta"] == ["Nova Augusta (2.06.56.13) [unidentified]"]
    assert len(s["lucus_empire"]) == 3
    assert s["empty"] == []


def test_training_membership_of_a_known_place(ptol):
    m = ptol["membership"]
    assert all(m["h98_lucus"].values())
    # Suel is one of the 143 added places: not used by the 98-city fits
    assert m["h98_suel"] == {"paper1": False, "baseline": False, "reference": True, "best": True}
    assert m["h241_suel"] == {"paper1": True, "baseline": False, "reference": True, "best": True}
    assert all(m["empire_roma"].values())


def test_page_replaces_the_known_dropdown():
    html = (CALC / "index.html").read_text(encoding="utf-8")
    app = (CALC / "app.js").read_text(encoding="utf-8")
    assert 'id="known"' not in html and '$("known")' not in app
    assert 'id="siteSearch"' in html and 'id="showKnown"' in html
