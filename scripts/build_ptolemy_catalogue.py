#!/usr/bin/env python3
"""
Build ``data/ptolemy_catalogue_points.csv``: **every** point entry of Ptolemy's *Geography*
2.2-7.4 that has coordinates (about 6,400 rows), identified or not. It is the search space of the
candidate finder (modern position -> Ptolemy entries) of the online calculator.

Same sources as ``scripts/build_empire_places.py`` (which it reuses for the chapter table):

* Ptolemaic coordinates and German locality names: Graßhoff & Defaux (2019), Zenodo
  doi:10.5281/zenodo.3585758 (CC BY 4.0); ``Ptolemy_Lon/Lat`` = Xi recension, Omega when Xi has
  no value; both kept;
* identification, when there is one: Hotham (2026) ``data/matches.csv`` (CC BY 4.0), with the
  Pleiades id and coordinates re-read from the Pleiades dump (CC BY 3.0); DARE positions
  (CC BY-SA) and Natural Earth towns keep their own ``modern_coord_source``.

``feature_type`` comes from Hotham's feature type when the entry is identified and otherwise from
the German locality name (``Kap ...`` cape, ``...-Mündung`` river mouth, ``Gebirge`` / ``Berg``
mountain, ``Quelle`` river source, ``Hafen`` / ``Golf`` / ``Bucht`` / ``Emporion`` port,
``Insel`` island, ``See`` lake); anything else is a ``city`` (settlement).

    python scripts/build_ptolemy_catalogue.py
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_empire_places as emp  # noqa: E402
import build_expanded_hispania as hisp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "ptolemy_catalogue_points.csv"
HOTHAM_TYPES = {**hisp.PLACE_TYPES, "island": "island"}
RULES = (  # (regex on the German locality, feature type), first match wins
    (r"M(ü|u)ndung", "river_mouth"),
    (r"^Kap\b|Vorgebirge", "cape"),
    (r"Quelle", "river_source"),
    (r"Gebirge|\bBerg\b|-Berg\b|Berge\b", "mountain"),
    (r"Hafen|\bGolf\b|Bucht|Emporion|Ankerplatz|Reede", "port"),
    (r"\bInsel\b|Inseln", "island"),
    (r"\bSee\b|-See\b|Sumpf", "lake"),
    (r"Fluss|Flusses|Zusammenfluss|Biegung", "river_point"),
)


def feature_type(locality: str) -> str:
    for pattern, kind in RULES:
        if re.search(pattern, str(locality)):
            return kind
    return "city"


def build() -> pd.DataFrame:
    hisp.fetch()
    src = Path(hisp.SRC)
    cat = pd.read_excel(src / "PtolemyCatalogue.xlsx")
    cat["ID"] = cat.ID.astype(str)
    matches = pd.read_csv(src / "hotham_matches.csv", dtype={"id": str}).set_index("id")
    pleiades = pd.read_csv(src / "pleiades-places-latest.csv.gz", low_memory=False)
    pleiades = pleiades.set_index(pleiades.id.astype(str))[["reprLat", "reprLong", "title"]]
    rows = []
    for _, c in cat.iterrows():
        cid = c.ID
        if cid[:4] not in emp.CHAPTERS:
            continue
        xi_ok = pd.notna(c.Longitude_Xi) and pd.notna(c.Latitude_Xi)
        om_ok = pd.notna(c.Longitude_Omega) and pd.notna(c.Latitude_Omega)
        if not (xi_ok or om_ok):
            continue  # peoples, regions and other entries without coordinates
        lon, lat = (
            (c.Longitude_Xi, c.Latitude_Xi) if xi_ok else (c.Longitude_Omega, c.Latitude_Omega)
        )
        province, region, status = emp.CHAPTERS[cid[:4]]
        rec = {
            "catalogue_id": cid,
            "name": hisp.readable_name(c.Locality),
            "catalogue_locality": c.Locality,
            "editors_modern_name": c.Modern_location if pd.notna(c.Modern_location) else "",
            "chapter": cid[:4],
            "province": province,
            "region_id": region,
            "region": emp.REGIONS[region],
            "empire_status": status,
            "feature_type": feature_type(c.Locality),
            "Ptolemy_Lon": lon,
            "Ptolemy_Lat": lat,
            "ptolemy_edition": "Xi" if xi_ok else "Omega",
            "Ptolemy_Lon_Xi": c.Longitude_Xi,
            "Ptolemy_Lat_Xi": c.Latitude_Xi,
            "Ptolemy_Lon_Omega": c.Longitude_Omega,
            "Ptolemy_Lat_Omega": c.Latitude_Omega,
            "identified": False,
            "identification": "",
            "identification_confidence": "",
            "Modern_Lat": np.nan,
            "Modern_Lon": np.nan,
            "pleiades_id": "",
            "identification_source": "",
            "modern_coord_source": "",
        }
        if cid in matches.index:
            m = matches.loc[cid]
            rec["feature_type"] = HOTHAM_TYPES.get(m.ftype, rec["feature_type"])
            mlat, mlon = m.lat, m.lon
            if m.source == "Pleiades":
                pid = str(int(m.gid))
                mlat, mlon = pleiades.loc[pid, "reprLat"], pleiades.loc[pid, "reprLong"]
                ident, coord = str(pleiades.loc[pid, "title"]), f"Pleiades {pid} (CC BY 3.0)"
                rec["pleiades_id"] = pid
            elif m.source == "DARE":
                ident, coord = str(m.gtitle), "DARE via Hotham 2026 (CC BY-SA)"
            elif m.source == "Natural Earth":
                ident, coord = str(m.gtitle), "Natural Earth (public domain)"
            else:
                ident = str(m.modern) if pd.notna(m.modern) else rec["editors_modern_name"]
                coord = "Hotham 2026 hand coordinates, ~5 km (CC BY 4.0)"
            if pd.notna(mlat) and pd.notna(mlon):
                rec.update(
                    identified=True,
                    identification=ident,
                    identification_confidence=hisp.confidence(m),
                    Modern_Lat=float(mlat),
                    Modern_Lon=float(mlon),
                    identification_source=f"{m.source}; match {m.method}/{m.confidence} "
                    "(Hotham 2026)",
                    modern_coord_source=coord,
                )
        rows.append(rec)
    df = pd.DataFrame(rows).sort_values("catalogue_id").reset_index(drop=True)
    df["recension_gap_deg"] = (
        np.hypot(
            df.Ptolemy_Lon_Xi - df.Ptolemy_Lon_Omega, df.Ptolemy_Lat_Xi - df.Ptolemy_Lat_Omega
        )
        .fillna(0.0)
        .round(3)
    )
    return df


def main() -> int:
    df = build()
    df.to_csv(OUT, index=False)
    print(f"{len(df)} entries with coordinates ({df.identified.sum()} identified) -> {OUT}")
    print(pd.crosstab(df.feature_type, df.identified))
    return 0


if __name__ == "__main__":
    sys.exit(main())
