#!/usr/bin/env python3
"""
Build ``data/ptolemy_oikoumene_places.csv``: every place of Ptolemy's *Geography* 2.2-7.4 whose
modern location has been identified (about 2,400 rows, the whole oikoumene).

Same sources and rules as ``scripts/build_expanded_hispania.py`` (which it reuses):

* Ptolemaic coordinates: Graßhoff & Defaux (2019), Zenodo doi:10.5281/zenodo.3585758 (CC BY 4.0);
  both recensions are kept, ``Ptolemy_Lon/Lat`` = Xi, Omega when Xi has no value;
* identifications and modern coordinates: Hotham (2026) ``data/matches.csv`` (CC BY 4.0) with
  Pleiades coordinates re-read from the Pleiades dump (CC BY 3.0); DARE positions (CC BY-SA) and
  Natural Earth towns keep their own ``modern_coord_source``; capes and river mouths are
  hand-placed by Hotham (~5 km).

On top of that it adds what the empire-wide model needs: the Ptolemaic province (catalogue
chapter), the Ptolemaic regional map (``region``), whether the province belonged to the Roman
Empire around AD 150, and a ``site_id`` that groups entries located at the same modern site
(they are left out together in the leave-one-out evaluation).

    python scripts/build_empire_places.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_expanded_hispania as hisp  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "ptolemy_oikoumene_places.csv"
SITE_KM = 3.0  # entries closer than this at the modern site share a ``site_id``

# chapter -> (province, Ptolemaic regional map, status of the province around AD 150)
# status: inside = Roman province(s); partial = partly Roman or client kingdoms (Britain south of
# the wall, Germania Magna, Bosporan Crimea, Colchis, Greater Armenia, Mesopotamia); outside.
IN, PART, OUT = "inside", "partial", "outside"
CHAPTERS = {
    "2.02": ("Hibernia (Ireland)", "EU01", OUT),
    "2.03": ("Albion (Britain)", "EU01", PART),
    "2.04": ("Baetica", "EU02", IN),
    "2.05": ("Lusitania", "EU02", IN),
    "2.06": ("Tarraconensis", "EU02", IN),
    "2.07": ("Aquitania", "EU03", IN),
    "2.08": ("Lugdunensis", "EU03", IN),
    "2.09": ("Belgica", "EU03", IN),
    "2.10": ("Narbonensis", "EU03", IN),
    "2.11": ("Germania Magna", "EU04", PART),
    "2.12": ("Raetia and Vindelicia", "EU05", IN),
    "2.13": ("Noricum", "EU05", IN),
    "2.14": ("Upper Pannonia", "EU05", IN),
    "2.15": ("Lower Pannonia", "EU05", IN),
    "2.16": ("Illyria and Dalmatia", "EU05", IN),
    "3.01": ("Italy", "EU06", IN),
    "3.02": ("Corsica", "EU06", IN),
    "3.03": ("Sardinia", "EU07", IN),
    "3.04": ("Sicily", "EU07", IN),
    "3.05": ("European Sarmatia", "EU08", OUT),
    "3.06": ("Taurica (Crimea)", "EU08", PART),
    "3.07": ("Iazyges Metanastae", "EU09", OUT),
    "3.08": ("Dacia", "EU09", IN),
    "3.09": ("Upper Moesia", "EU09", IN),
    "3.10": ("Lower Moesia", "EU09", IN),
    "3.11": ("Thrace", "EU09", IN),
    "3.12": ("Thracian Chersonese", "EU09", IN),
    "3.13": ("Macedonia", "EU10", IN),
    "3.14": ("Epirus", "EU10", IN),
    "3.15": ("Achaia", "EU10", IN),
    "3.16": ("Peloponnese", "EU10", IN),
    "3.17": ("Crete", "EU10", IN),
    "4.01": ("Mauretania Tingitana", "AF01", IN),
    "4.02": ("Mauretania Caesariensis", "AF01", IN),
    "4.03": ("Africa", "AF02", IN),
    "4.04": ("Cyrenaica", "AF03", IN),
    "4.05": ("Marmarica and Egypt", "AF03", IN),
    "4.06": ("Inner Libya", "AF04", OUT),
    "4.07": ("Ethiopia below Egypt", "AF04", OUT),
    "4.08": ("Inner Ethiopia", "AF04", OUT),
    "5.01": ("Pontus and Bithynia", "AS01", IN),
    "5.02": ("Asia", "AS01", IN),
    "5.03": ("Lycia", "AS01", IN),
    "5.04": ("Galatia", "AS01", IN),
    "5.05": ("Pamphylia", "AS01", IN),
    "5.06": ("Cappadocia", "AS01", IN),
    "5.07": ("Lesser Armenia", "AS01", IN),
    "5.08": ("Cilicia", "AS01", IN),
    "5.09": ("Asiatic Sarmatia", "AS02", OUT),
    "5.10": ("Colchis", "AS03", PART),
    "5.11": ("Iberia (Caucasus)", "AS03", OUT),
    "5.12": ("Albania (Caucasus)", "AS03", OUT),
    "5.13": ("Greater Armenia", "AS03", PART),
    "5.14": ("Cyprus", "AS04", IN),
    "5.15": ("Syria", "AS04", IN),
    "5.16": ("Judaea", "AS04", IN),
    "5.17": ("Arabia Petraea", "AS04", IN),
    "5.18": ("Mesopotamia", "AS04", PART),
    "5.19": ("Arabia Deserta", "AS04", OUT),
    "5.20": ("Babylonia", "AS04", OUT),
    "6.01": ("Assyria", "AS05", OUT),
    "6.02": ("Media", "AS05", OUT),
    "6.03": ("Susiana", "AS05", OUT),
    "6.04": ("Persis", "AS05", OUT),
    "6.05": ("Parthia", "AS05", OUT),
    "6.06": ("Carmania Deserta", "AS05", OUT),
    "6.07": ("Arabia Felix", "AS06", OUT),
    "6.08": ("Carmania", "AS06", OUT),
    "7.01": ("India within the Ganges", "AS10", OUT),
    "7.02": ("India beyond the Ganges", "AS11", OUT),
    "7.03": ("Land of the Sinae", "AS11", OUT),
    "7.04": ("Taprobane (Sri Lanka)", "AS12", OUT),
}
for _ch in ("6.09", "6.10", "6.11", "6.12", "6.13", "6.14"):
    CHAPTERS[_ch] = (
        {
            "6.09": "Hyrcania",
            "6.10": "Margiana",
            "6.11": "Bactria",
            "6.12": "Sogdiana",
            "6.13": "Sacae",
            "6.14": "Scythia within Imaus",
        }[_ch],
        "AS07",
        OUT,
    )
CHAPTERS.update(
    {
        "6.15": ("Scythia beyond Imaus", "AS08", OUT),
        "6.16": ("Serica", "AS08", OUT),
        "6.17": ("Aria", "AS09", OUT),
        "6.18": ("Paropanisadae", "AS09", OUT),
        "6.19": ("Drangiana", "AS09", OUT),
        "6.20": ("Arachosia", "AS09", OUT),
        "6.21": ("Gedrosia", "AS09", OUT),
    }
)
REGIONS = {
    "EU01": "British Isles",
    "EU02": "Iberia",
    "EU03": "Gaul",
    "EU04": "Germany",
    "EU05": "Alps and Danube",
    "EU06": "Italy and Corsica",
    "EU07": "Sardinia and Sicily",
    "EU08": "Sarmatia and Crimea",
    "EU09": "Dacia, Moesia, Thrace",
    "EU10": "Greece",
    "AF01": "Mauretania",
    "AF02": "Roman Africa",
    "AF03": "Cyrenaica and Egypt",
    "AF04": "Inner Libya and Ethiopia",
    "AS01": "Asia Minor",
    "AS02": "Asiatic Sarmatia",
    "AS03": "Caucasus and Armenia",
    "AS04": "Cyprus, Syria, Mesopotamia",
    "AS05": "Media and Persia",
    "AS06": "Arabia",
    "AS07": "Central Asia",
    "AS08": "Scythia and Serica",
    "AS09": "Afghanistan and Gedrosia",
    "AS10": "India",
    "AS11": "Further India and China",
    "AS12": "Taprobane",
}


def build() -> pd.DataFrame:
    hisp.fetch()
    src = Path(hisp.SRC)
    cat = pd.read_excel(src / "PtolemyCatalogue.xlsx").set_index("ID")
    matches = pd.read_csv(src / "hotham_matches.csv", dtype={"id": str}).set_index("id")
    pleiades = pd.read_csv(src / "pleiades-places-latest.csv.gz", low_memory=False)
    pleiades = pleiades.set_index(pleiades.id.astype(str))[
        ["reprLat", "reprLong", "title", "locationPrecision"]
    ]
    rows = []
    for cid, m in matches.iterrows():
        if m.ftype not in hisp.PLACE_TYPES or cid[:4] not in CHAPTERS or cid not in cat.index:
            continue  # islands as points are not used (as for Hispania)
        c = cat.loc[cid]
        xi_ok = pd.notna(c.Longitude_Xi) and pd.notna(c.Latitude_Xi)
        lon, lat = (
            (c.Longitude_Xi, c.Latitude_Xi) if xi_ok else (c.Longitude_Omega, c.Latitude_Omega)
        )
        if pd.isna(lon) or pd.isna(lat):
            continue
        mlat, mlon, prec = m.lat, m.lon, ""
        if m.source == "Pleiades":
            pid = str(int(m.gid))
            mlat, mlon = pleiades.loc[pid, "reprLat"], pleiades.loc[pid, "reprLong"]
            prec = pleiades.loc[pid, "locationPrecision"]
            ident = f"Pleiades {pid} ({pleiades.loc[pid, 'title']})"
            coord_src = f"Pleiades {pid} (CC BY 3.0)"
        elif m.source == "DARE":
            ident, coord_src = f"DARE ({m.gtitle})", "DARE via Hotham 2026 (CC BY-SA)"
        elif m.source == "Natural Earth":
            ident, coord_src = f"Natural Earth ({m.gtitle})", "Natural Earth (public domain)"
        else:
            ident = "editors' identification, hand-placed by Hotham 2026"
            coord_src = "Hotham 2026 hand coordinates, ~5 km (CC BY 4.0)"
        province, region, status = CHAPTERS[cid[:4]]
        rows.append(
            {
                "catalogue_id": cid,
                "City": hisp.readable_name(c.Locality, cid),
                "Ptolemy_Lon": lon,
                "Ptolemy_Lat": lat,
                "Modern_Lon": mlon,
                "Modern_Lat": mlat,
                "province": province,
                "chapter": cid[:4],
                "region_id": region,
                "region": REGIONS[region],
                "empire_status": status,
                "place_type": hisp.PLACE_TYPES[m.ftype],
                "confidence": hisp.confidence(m),
                "ptolemy_edition": "Xi" if xi_ok else "Omega",
                "Ptolemy_Lon_Xi": c.Longitude_Xi,
                "Ptolemy_Lat_Xi": c.Latitude_Xi,
                "Ptolemy_Lon_Omega": c.Longitude_Omega,
                "Ptolemy_Lat_Omega": c.Latitude_Omega,
                "catalogue_locality": c.Locality,
                "editors_modern_name": c.Modern_location,
                "identification_source": f"{ident}; match {m.method}/{m.confidence} (Hotham 2026)",
                "modern_coord_source": coord_src,
                "pleiades_precision": prec,
            }
        )
    df = pd.DataFrame(rows).sort_values("catalogue_id").reset_index(drop=True)
    df["recension_gap_deg"] = np.hypot(
        df.Ptolemy_Lon_Xi - df.Ptolemy_Lon_Omega, df.Ptolemy_Lat_Xi - df.Ptolemy_Lat_Omega
    ).round(3)
    # homonyms get their catalogue number appended
    dup = df.City.duplicated(keep=False)
    df.loc[dup, "City"] = df.City[dup] + " [" + df.catalogue_id[dup] + "]"
    # entries at the same modern site (a place listed twice) share a site_id (single linkage)
    earth_km = 6371.0088
    xy = earth_km * np.column_stack(
        [
            np.radians(df.Modern_Lon) * np.cos(np.radians(df.Modern_Lat)),
            np.radians(df.Modern_Lat),
        ]
    )
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(xy).query_pairs(SITE_KM, output_type="ndarray")
    n = len(df)
    adj = np.zeros((n, n), bool)
    adj[pairs[:, 0], pairs[:, 1]] = True
    _, df["site_id"] = connected_components(adj, directed=False)
    return df


def main() -> int:
    df = build()
    df.to_csv(OUT, index=False)
    print(f"{len(df)} places, {df.site_id.nunique()} distinct sites -> {OUT}")
    print(pd.crosstab(df.region, df.confidence))
    return 0


if __name__ == "__main__":
    sys.exit(main())
