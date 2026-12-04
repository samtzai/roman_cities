# Oikoumene dataset: sources, licences and construction

`ptolemy_oikoumene_places.csv` (2,428 rows) = every point feature of Ptolemy's *Geography*
2.2-7.4 (city, river mouth, cape, port) with an identified modern location. Rebuild with
`python scripts/build_empire_places.py` (downloads the sources into the git-ignored
`data/external/sources/`, shared with `scripts/build_expanded_hispania.py`).

| What | Source | Licence |
|---|---|---|
| Ptolemaic coordinates (Omega and Xi) | Graßhoff & Defaux (2019), *Catalog of Ptolemy's Geography, main books*, Zenodo, doi:[10.5281/zenodo.3585758](https://doi.org/10.5281/zenodo.3585758) | CC BY 4.0 |
| Identification -> gazetteer match, hand coordinates for capes / river mouths | Hotham (2026), *Ptolemy's world, measured*, [github.com/Tristan-Hotham/ptolemy](https://github.com/Tristan-Hotham/ptolemy) `data/matches.csv`, commit `03f01b6c`; paper doi:[10.5281/zenodo.23882603](https://doi.org/10.5281/zenodo.23882603) | data CC BY 4.0 |
| Modern coordinates of gazetteer matches | [Pleiades](https://pleiades.stoa.org) places dump (`reprLat`, `reprLong`, `locationPrecision`) | CC BY 3.0 |
| Modern coordinates of 107 matches | DARE (Digital Atlas of the Roman Empire) via Hotham | **CC BY-SA** (share-alike) |

Rows whose coordinates come from DARE carry it in `modern_coord_source`; filter them out if a
share-alike licence is a problem for a derived release. 7 rows use Natural Earth towns.

Differences with the Hispania table (`roman_places_hispania_expanded.csv`): Hispania keeps the 98
curated Müller cities; here Hispania is rebuilt from the same sources as every other region
(249 places, Xi recension), so the two Hispania results are comparable but not identical.

## Columns

`City, Ptolemy_Lon, Ptolemy_Lat, Modern_Lon, Modern_Lat` (Xi recension, Omega when Xi has no
value), both recensions (`Ptolemy_{Lon,Lat}_{Xi,Omega}`), `recension_gap_deg`, `catalogue_id`
(book.chapter.section.entry), `chapter`, `province` (catalogue chapter), `region_id` / `region`
(Ptolemy's 26 regional maps), `empire_status` (`inside` / `partial` / `outside` the Roman Empire
around AD 150, assigned by province, see the table in `scripts/build_empire_places.py`),
`place_type`, `confidence` (`certain` = ancient and modern name both agree with the gazetteer;
`probable` = one name, or hand-placed with high confidence; `uncertain` = hand-placed medium or
the gazetteer title carries `?`), `pleiades_precision`, `identification_source`,
`modern_coord_source`, and `site_id`: entries within 3 km of each other at the modern site (the
same place listed twice) share an id and are held out together in the evaluation.
