#!/usr/bin/env python3
"""
Build ``data/roman_places_hispania_expanded.{xlsx,csv}``.

The original 98 curated cities (Müller coordinates from ``roman_cities_98_curated_muller.xlsx``)
are kept unchanged and flagged ``is_original98``. New rows are the other places of Ptolemy's
Geography 2.4-2.6 (Baetica, Lusitania, Tarraconensis) whose modern location has been
identified, taken from:

* Ptolemaic coordinates: Graßhoff & Defaux (2019), *Catalog of Ptolemy's Geography, main
  books*, Zenodo, doi:10.5281/zenodo.3585758 (CC BY 4.0), based on Stückelberger & Graßhoff
  (2006). Both recensions are kept; the dataset columns use Xi (Vaticanus gr. 191, the closest
  to the existing Müller values) and fall back to Omega when Xi has no coordinates.
* Identifications / modern coordinates: T. Hotham (2026), *Ptolemy's world, measured*,
  github.com/Tristan-Hotham/ptolemy ``data/matches.csv`` (CC BY 4.0), which matches the
  editors' identifications to Pleiades (re-read here from the Pleiades dump, CC BY 3.0) or
  DARE (CC BY-SA), or gives hand coordinates (~5 km) for capes and river mouths.

Usage::

    python scripts/build_expanded_hispania.py          # downloads sources to data/external/
"""

import os
import re
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "external", "sources")
HOTHAM_COMMIT = "03f01b6c8e37dafa89f00d5ab6317f6d1a0a1c84"
SOURCES = {
    "PtolemyCatalogue.xlsx": "https://zenodo.org/api/records/3585758/files/PtolemyCatalogue.xlsx/content",
    "hotham_matches.csv": f"https://raw.githubusercontent.com/Tristan-Hotham/ptolemy/{HOTHAM_COMMIT}/data/matches.csv",
    "pleiades-places-latest.csv.gz": "https://atlantides.org/downloads/pleiades/dumps/pleiades-places-latest.csv.gz",
}
PROVINCES = {"2.04": "Baetica", "2.05": "Lusitania", "2.06": "Tarraconensis"}
PLACE_TYPES = {"settlement": "city", "mouth": "river_mouth", "cape": "cape", "harbour": "port"}
ISLAND_SECTIONS = ("2.06.77", "2.06.78")  # Pityusae and Baliares
OUT = os.path.join(ROOT, "data", "roman_places_hispania_expanded")


def fetch() -> None:
    os.makedirs(SRC, exist_ok=True)
    for name, url in SOURCES.items():
        path = os.path.join(SRC, name)
        if not os.path.exists(path):
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, path + ".part")
            os.replace(path + ".part", path)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def readable_name(locality: str) -> str:
    """Catalogue names are German; make the feature suffixes readable (raw name kept too)."""
    name = str(locality).replace("*", "").strip()
    name = re.sub(
        r"-Mündung\b( \((\w+)\))?",
        lambda m: (
            " (river mouth"
            + {"westliche": ", western", "östliche": ", eastern"}.get(m.group(2) or "", "")
            + ")"
        ),
        name,
    )
    name = re.sub(r"^Kap (.*)$", r"\1 (cape)", name)
    name = re.sub(r"^(.*)-Hafen$", r"\1 (port)", name)
    return name


def confidence(m) -> str:
    """certain: the gazetteer's ancient and modern names both agree with the editors;
    probable: one name only, or hand-placed with high confidence; uncertain otherwise or
    when the gazetteer itself marks the identification with '?'."""
    if "?" in str(m.gtitle) or "?" in str(m.modern):
        return "uncertain"
    if m.method == "gaz-both" and m.confidence == "high":
        return "certain"
    if m.confidence == "high" or m.method in ("gaz-anc", "gaz-mod"):
        return "probable"
    return "uncertain"


def build() -> pd.DataFrame:
    cat = pd.read_excel(os.path.join(SRC, "PtolemyCatalogue.xlsx")).set_index("ID")
    matches = pd.read_csv(os.path.join(SRC, "hotham_matches.csv"))
    matches = matches[matches.id.str[:4].isin(PROVINCES)].set_index("id")
    pleiades = pd.read_csv(os.path.join(SRC, "pleiades-places-latest.csv.gz"), low_memory=False)
    pleiades = pleiades.set_index(pleiades.id.astype(str))[["reprLat", "reprLong", "title"]]

    ids98 = pd.read_csv(os.path.join(ROOT, "data", "roman_cities_98_catalogue_ids.csv"))
    mu = pd.read_excel(os.path.join(ROOT, "data", "roman_cities_98_curated_muller.xlsx"))
    mu["City"] = mu.City.str.strip().replace({"ACCINIPO": "ACINIPPO"})
    mu = mu.merge(ids98[["City", "catalogue_id"]], on="City", how="left", validate="1:1")
    assert mu.catalogue_id.notna().all(), "every original city must have a catalogue id"

    def ptol(cid):
        c = cat.loc[cid]
        return {
            "Ptolemy_Lon_Xi": c.Longitude_Xi,
            "Ptolemy_Lat_Xi": c.Latitude_Xi,
            "Ptolemy_Lon_Omega": c.Longitude_Omega,
            "Ptolemy_Lat_Omega": c.Latitude_Omega,
            "catalogue_locality": c.Locality,
            "editors_modern_name": c.Modern_location,
        }

    rows = []
    for _, r in mu.iterrows():
        cid = r.catalogue_id
        row = {
            "City": r.City,
            "Ptolemy_Lon": r.Ptolemy_Lon,
            "Ptolemy_Lat": r.Ptolemy_Lat,
            "Modern_Lon": r.Modern_Lon,
            "Modern_Lat": r.Modern_Lat,
            "catalogue_id": cid,
            "province": PROVINCES[cid[:4]],
            "place_type": "city",
            "is_island": False,
            "is_original98": True,
            "ptolemy_edition": "muller (original dataset)",
            "ptolemy_source": "roman_cities_98_curated_muller.xlsx",
            "identification_source": "original curated dataset",
            "modern_coord_source": "original curated dataset",
            "confidence": "curated",
        }
        row.update(ptol(cid))
        rows.append(row)

    used = set(mu.catalogue_id)
    for cid, m in matches.iterrows():
        if cid in used:
            continue
        p = ptol(cid)
        xi_ok = pd.notna(p["Ptolemy_Lon_Xi"]) and pd.notna(p["Ptolemy_Lat_Xi"])
        lon, lat = (
            (p["Ptolemy_Lon_Xi"], p["Ptolemy_Lat_Xi"])
            if xi_ok
            else (p["Ptolemy_Lon_Omega"], p["Ptolemy_Lat_Omega"])
        )
        if pd.isna(lon) or pd.isna(lat):
            continue
        mlat, mlon = m.lat, m.lon
        if m.source == "Pleiades":
            pid = str(int(m.gid))
            mlat, mlon = pleiades.loc[pid, "reprLat"], pleiades.loc[pid, "reprLong"]
            ident = f"Pleiades {pid} ({pleiades.loc[pid, 'title']})"
            coord_src = f"Pleiades {pid} (CC BY 3.0)"
        elif m.source == "DARE":
            ident = f"DARE ({m.gtitle})"
            coord_src = "DARE via Hotham 2026 (CC BY-SA)"
        else:
            ident = "editors' identification, hand-placed by Hotham 2026"
            coord_src = "Hotham 2026 hand coordinates, ~5 km (CC BY 4.0)"
        row = {
            "City": readable_name(p["catalogue_locality"]),
            "Ptolemy_Lon": lon,
            "Ptolemy_Lat": lat,
            "Modern_Lon": mlon,
            "Modern_Lat": mlat,
            "catalogue_id": cid,
            "province": PROVINCES[cid[:4]],
            "place_type": PLACE_TYPES.get(m.ftype, m.ftype),
            "is_island": cid.startswith(ISLAND_SECTIONS),
            "is_original98": False,
            "ptolemy_edition": "Xi" if xi_ok else "Omega (no Xi value)",
            "ptolemy_source": "Grasshoff & Defaux 2019, doi:10.5281/zenodo.3585758 (CC BY 4.0)",
            "identification_source": f"{ident}; match {m.method}/{m.confidence} (Hotham 2026)",
            "modern_coord_source": coord_src,
            "confidence": confidence(m),
        }
        row.update(p)
        rows.append(row)
    df = pd.DataFrame(rows)

    # disagreement between the two recensions (large gaps often mean a copying error)
    df["recension_gap_deg"] = np.hypot(
        df.Ptolemy_Lon_Xi - df.Ptolemy_Lon_Omega, df.Ptolemy_Lat_Xi - df.Ptolemy_Lat_Omega
    ).round(3)

    # new rows that duplicate an original city (same site, same Ptolemaic position)
    orig = df[df.is_original98]
    df["duplicate_of"] = ""
    for i, r in df[~df.is_original98].iterrows():
        d_mod = haversine_km(r.Modern_Lat, r.Modern_Lon, orig.Modern_Lat, orig.Modern_Lon)
        d_pt = np.hypot(orig.Ptolemy_Lon - r.Ptolemy_Lon, orig.Ptolemy_Lat - r.Ptolemy_Lat)
        twin = (d_mod < 5) & (d_pt < 0.34)
        if twin.any():
            df.loc[i, "duplicate_of"] = orig.City[twin].iloc[0]
    return df


def main() -> None:
    fetch()
    df = build()
    df.to_excel(OUT + ".xlsx", index=False)
    df.to_csv(OUT + ".csv", index=False)
    new = df[~df.is_original98]
    print(f"{len(df)} rows: {df.is_original98.sum()} original + {len(new)} new")
    print(pd.crosstab(new.place_type, new.confidence))
    print(f"recension gap >= 0.5 deg: {(new.recension_gap_deg >= 0.5).sum()} new rows")
    print(
        f"islands: {new.is_island.sum()}, duplicates of originals: {(new.duplicate_of != '').sum()}"
    )


if __name__ == "__main__":
    sys.exit(main())
