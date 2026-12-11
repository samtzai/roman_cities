"""Place-name spellings: one standard across datasets, calculator bundles and builders."""

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import build_expanded_hispania as hisp  # noqa: E402

GERMAN = re.compile(
    r"[äöüßÄÖÜ]|\bbzw\b|\b(?:der|des|den|dem|von|vom|bei|mit|und|zum|zur|nach|jenseits|gegen)\b"
    r"|(?:gebirge|berg|insel|golf|quelle|mündung)\b",
    re.IGNORECASE,
)


@pytest.fixture(scope="module")
def expanded() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "roman_places_hispania_expanded.csv", keep_default_na=False)


def test_original_names_standard(expanded):
    orig = expanded[expanded.is_original98]
    assert len(orig) == 98 and orig.City.is_unique
    assert not any(c == c.upper() for c in orig.City)  # no ALL-CAPS labels left
    assert {"Lucus Augusti", "Carthago Nova", "Interamnium Flavium", "Aquae Flaviae", "Lancia",
            "Augusta Emerita", "Tude", "Gades", "Metellinum"} <= set(orig.City)  # fmt: skip
    assert not {"LUCUS AUGUSTA", "CARTAGO NOVA", "LANCIATI", "Lucus Augusta"} & set(orig.City)


def test_original_names_follow_the_mapping(expanded):
    ids = pd.read_csv(ROOT / "data" / "roman_cities_98_catalogue_ids.csv")
    orig = expanded[expanded.is_original98]
    assert set(ids.City) == set(orig.City)
    assert set(ids.catalogue_id) == set(orig.catalogue_id)
    assert all(hisp.original_name(k) == v for k, v in hisp.ORIGINAL_NAMES.items())
    assert hisp.original_name("TOLETUM") == "Toletum"
    assert hisp.original_name("ILIPA MAGNA") == "Ilipa Magna"


def test_new_names_come_from_the_catalogue(expanded):
    new = expanded[~expanded.is_original98]
    got = [
        hisp.readable_name(loc, cid)
        for loc, cid in zip(new.catalogue_locality, new.catalogue_id, strict=True)
    ]
    assert got == new.City.tolist()
    assert not new.City.str.contains(GERMAN).any()
    dup = expanded[expanded.duplicate_of != ""]
    assert set(dup.duplicate_of) <= set(expanded[expanded.is_original98].City)


@pytest.mark.parametrize(
    ("locality", "cid", "expected"),
    [
        ("des Charidemus (cape)", None, "Charidemus (cape)"),
        ("Heiliges Kap", None, "Sacrum Promontorium (cape)"),
        ("Heiligtum der Venus", "2.06.20.06", "Templum Veneris (Aphrodisium)"),
        ("Lapatia Coru bzw. Trileucum (cape)", None, "Lapatia Coru / Trileucum (cape)"),
        ("Edeta bzw. Liria", None, "Edeta / Liria"),
        ("Callipus-Mündung (Calopus-Mündung)", None, "Callipus / Calopus (river mouth)"),
        ("Calpe,Säule des Inneren Meeres", None, "Calpe (Pillar of the Inner Sea)"),
        ("Onoba Ästuaria", None, "Onoba Aestuaria"),
        ("Anas-Mündung (westliche)", None, "Anas (river mouth, western)"),
        ("Kap Nerium", None, "Nerium (cape)"),
        ("Vindion-Gebirge (W-Ende)", None, "Vindion Mountains (W end)"),
        ("Danuvius (Einmündung des Arabon)", None, "Danuvius (confluence of Arabon)"),
    ],
)
def test_readable_name(locality, cid, expected):
    assert hisp.readable_name(locality, cid) == expected


def test_catalogue_names_have_no_german():
    cat = pd.read_csv(ROOT / "data" / "ptolemy_catalogue_points.csv", keep_default_na=False)
    got = [
        hisp.readable_name(loc, cid)
        for loc, cid in zip(cat.catalogue_locality, cat.catalogue_id, strict=True)
    ]
    assert got == cat.name.tolist()
    assert not cat.name.str.contains(GERMAN).any()


def test_empire_names_have_no_german():
    emp = pd.read_csv(ROOT / "data" / "ptolemy_oikoumene_places.csv", keep_default_na=False)
    assert emp.City.is_unique
    assert not emp.City.str.contains(GERMAN).any()


@pytest.mark.parametrize("bundle", ["calculator", "calculator/empire"])
def test_bundles_use_standard_names(bundle):
    models = json.loads((ROOT / bundle / "models.json").read_text("utf-8"))
    ref = json.loads((ROOT / bundle / "reference_predictions.json").read_text("utf-8"))
    names = [p["name"] for p in models["places"]]
    assert names == ref["places"]
    assert not [n for n in names if GERMAN.search(n) or (n == n.upper() and len(n) > 3)]
    cand = json.loads((ROOT / bundle / "candidates.json").read_text("utf-8"))
    entries = cand["entries"]
    assert not [n for n in entries["name"] if GERMAN.search(n)]
