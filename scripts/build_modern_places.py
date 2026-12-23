"""Modern-place list of the calculator's search box (calculator/modern_places.json).

    python3 scripts/build_modern_places.py

For every identified entry of the Hispania and Empire candidate catalogues
(calculator/candidates.json, calculator/empire/candidates.json) it finds a modern name:

* the editors' modern name of the catalogue (``editors_modern_name`` of
  data/ptolemy_catalogue_points.csv), with its German words translated to English
  ("bei Lugo" -> "near Lugo", "Guadiana-Mündung" -> "Guadiana mouth"); failing that, a modern
  name given after " / " in the identification ("Augusta Emerita / Mérida" -> "Mérida").

To keep the files small (the bundles have size limits in the tests), the output stores only
these modern names, because the page already loads the rest:

* ``known``: the modern name of each known place, in the order of models.json ``places``
  (ancient name and modern coordinates come from models.json);
* ``extra``: ``[catalogue entry index, modern name]`` for identified catalogue entries that are
  not known places (3 in Hispania, none in the Empire); their ancient name and coordinates come
  from candidates.json.

The page uses the list for the local suggestions of the modern-place search and to name the
known place of the in-sample warning.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CALC = ROOT / "calculator"

# German words of the editors' modern names (Mueller's catalogue) -> English
WORDS = [
    (r"\bbeim\b", "near"),
    (r"\bbei\b", "near"),
    (r"\bnahe\b", "near"),
    (r"\bKap\b", "Cape"),
    (r"\bGolf von\b", "Gulf of"),
    (r"\bBucht von\b", "bay of"),
    (r"-Mündung\b", " mouth"),
    (r"\bMündung\b", "mouth"),
    (r"-Quellen\b", " sources"),
    (r"-Quelle\b", " source"),
    (r"\bQuellgebiet\b", "headwaters"),
    (r"\bEinmündung\b", "confluence"),
    (r"\bZusammenfluss\b", "confluence"),
    (r"\bAusfluss\b", "outflow"),
    (r"\bBiegung\b", "bend"),
    (r"\bKrümmung\b", "bend"),
    (r"\bAufteilung\b", "division"),
    (r"\bSpaltung\b", "split"),
    (r"\bOberlauf\b", "upper course"),
    (r"\bAnlegeplatz\b", "landing place"),
    (r"\bÜbergang\b", "crossing"),
    (r"\bÄstuar\b", "estuary"),
    (r"\bInseln\b", "islands"),
    (r"-Inseln\b", " islands"),
    (r"-Insel\b", " island"),
    (r"\bInsel\b", "island"),
    (r"-See\b", " lake"),
    (r"\bStadt auf\b", "town on"),
    (r"\bStadt\b", "town"),
    (r"\bHalbinsel\b", "peninsula"),
    (r"\bBucht\b", "bay"),
    (r"\bGolf\b", "gulf"),
    (r"\bGebiet\b", "area"),
    (r"\bMitte\b", "middle"),
    (r"\bwestlicher Teil\b", "western part"),
    (r"\böstlicher Teil\b", "eastern part"),
    (r"\bPyrenäen\b", "Pyrenees"),
    (r"\bDonau\b", "Danube"),
    (r"\bRhein\b", "Rhine"),
    (r"\bThemse\b", "Thames"),
    (r"\bEuphrat\b", "Euphrates"),
    (r"\bPiräus\b", "Piraeus"),
    (r"\bÄgina\b", "Aegina"),
    (r"\bÄtna\b", "Etna"),
    (r"\bbzw\.?(?=\s|$)", "/"),
    (r"\bFelsen\b", "rock"),
]
PHRASES = [
    (r"\bam\b", "at"),
    (r"\bauf\b", "on"),
    (r"\baus\b", "from"),
    (r"\bdes\b", "of the"),
    (r"\bder\b", "of the"),
    (r"\bdem\b", "the"),
    (r"\bdie\b", "the"),
    (r"\bin\b", "into"),
    (r"\bmit\b", "with"),
    (r"\bund\b", "and"),
    (r"\bvon\b", "of"),
    (r"\bkleinen\b", "small"),
    (r"\berste\b", "first"),
    (r"\bzweite\b", "second"),
    (r"\bdritte\b", "third"),
    (r"\bOsten\b", "east"),
    (r"\bWesten\b", "west"),
    (r"\bNorden\b", "north"),
    (r"\bSüden\b", "south"),
]


def english(name: str) -> str:
    s = " ".join(str(name).split())
    for pat, rep in WORDS:
        s = re.sub(pat, rep, s)
    if re.search(
        r"\b(near|confluence|mouth|source|sources|headwaters|bend|outflow|crossing|division|split)\b",
        s,
    ):
        for pat, rep in PHRASES:
            s = re.sub(pat, rep, s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    return s.strip()


def slash_modern(ident: str, ancient: str) -> str:
    """Modern name after ' / ' in an identification such as 'Augusta Emerita / Mérida'."""
    if " / " not in ident:
        return ""
    tail = ident.split(" / ")[-1].strip().rstrip("?")
    return "" if not tail or tail.lower() == ancient.lower() else tail


def build(kind: str) -> list[list]:
    folder = CALC / "empire" if kind == "empire" else CALC
    cat = json.loads((folder / "candidates.json").read_text(encoding="utf-8"))
    places = json.loads((folder / "models.json").read_text(encoding="utf-8"))["places"]
    src = pd.read_csv(ROOT / "data" / "ptolemy_catalogue_points.csv").set_index("catalogue_id")
    e = cat["entries"]
    out = []
    for i, cid in enumerate(e["id"]):
        j = e["ident"][i]
        if j < 0:
            continue
        ident = cat["idents"][j]
        ancient = e["name"][i]
        ed = src.loc[cid, "editors_modern_name"]
        modern = english(ed) if isinstance(ed, str) and ed.strip() else ""
        if not modern:
            modern = slash_modern(str(ident[0]), ancient)
        k = e["known"][i]
        if k >= 0:
            lat, lon = places[k]["lat"], places[k]["lon"]
        else:
            lat, lon = ident[1], ident[2]
        orig = 1 if (k >= 0 and kind != "empire" and places[k].get("original")) else 0
        out.append([modern, ancient, round(float(lat), 5), round(float(lon), 5), k, orig, cid])
    return out


def compact(kind: str) -> dict:
    """Only the modern names: one per known place (models.json order) and the extra entries."""
    folder = CALC / "empire" if kind == "empire" else CALC
    cat = json.loads((folder / "candidates.json").read_text(encoding="utf-8"))
    n_known = len(json.loads((folder / "models.json").read_text(encoding="utf-8"))["places"])
    e = cat["entries"]
    by_id = {cid: i for i, cid in enumerate(e["id"])}
    known = [""] * n_known
    extra = []
    for modern, _ancient, _lat, _lon, k, _orig, cid in build(kind):
        if k >= 0:
            known[k] = modern
        else:
            extra.append([by_id[cid], modern])
    return {"known": known, "extra": extra}


def outputs() -> dict[Path, str]:
    """The two files and their content (Hispania at the top level, the Empire in empire/)."""
    about = "Modern-place search of the calculator: see scripts/build_modern_places.py"
    return {
        CALC / "modern_places.json": json.dumps(
            {"name": "roman_cities_modern_places", "about": about, **compact("hispania")},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n",
        CALC / "empire" / "modern_places.json": json.dumps(
            {"name": "roman_cities_modern_places", "about": about, **compact("empire")},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        + "\n",
    }


def main() -> None:
    for path, text in outputs().items():
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path} ({len(text.encode('utf-8'))} bytes)")


if __name__ == "__main__":
    main()
