# Expanded Hispania dataset: sources, licences and construction

`roman_places_hispania_expanded.xlsx` / `.csv` (250 rows) = the 98 curated cities, **unchanged**
(Müller values of `roman_cities_98_curated_muller.xlsx`, `is_original98 = True`) + 152 other places
of Ptolemy's *Geography* 2.4-2.6 (Baetica, Lusitania, Tarraconensis) with an identified modern
location. Rebuild with `python scripts/build_expanded_hispania.py` (downloads the sources below
into the git-ignored `data/external/sources/`).

## Sources

| What | Source | Licence |
|---|---|---|
| Ptolemaic coordinates (both recensions, Omega and Xi) | G. Graßhoff & G. Defaux (2019), *Catalog of Ptolemy's Geography, main books*, Zenodo, doi:[10.5281/zenodo.3585758](https://doi.org/10.5281/zenodo.3585758), digitised from A. Stückelberger & G. Graßhoff (eds.), *Klaudios Ptolemaios. Handbuch der Geographie*, Basel 2006 | CC BY 4.0 |
| Identification -> gazetteer match, hand coordinates for capes / river mouths | T. Hotham (2026), *Ptolemy's world, measured*, [github.com/Tristan-Hotham/ptolemy](https://github.com/Tristan-Hotham/ptolemy) `data/matches.csv`, commit `03f01b6c` | data CC BY 4.0 (code MIT) |
| Modern coordinates of gazetteer matches | [Pleiades](https://pleiades.stoa.org) places dump (`reprLat`, `reprLong`), re-read from the dump, not copied from Hotham | CC BY 3.0 |
| Original 98 cities | this repository (`roman_cities_98_curated_muller.xlsx`) | - |

The modern identifications themselves are those of the Stückelberger & Graßhoff edition
(`editors_modern_name`, in German); Hotham matched them to Pleiades by ancient + modern name.
DARE positions in Hotham's file (CC BY-SA) only occur for cities already in the original 98, so
no share-alike data enters the new rows.

## Columns

* `City, Ptolemy_Lon, Ptolemy_Lat, Modern_Lon, Modern_Lat`: the columns used by the models.
  Originals: Müller values from the curated file. New rows: **Xi** recension (Omega when Xi has
  no value, 1 row), see `ptolemy_edition`.
* `Ptolemy_{Lon,Lat}_{Xi,Omega}`: both recensions of Graßhoff & Defaux for every row.
* `recension_gap_deg`: distance between the Xi and Omega positions (>= 0.5° for 27 of the
  150 new rows with both; e.g. Turmogum lat 44° in Xi vs 40°15' in Omega, likely a copying error).
* `catalogue_id` (e.g. `2.04.05.13`, chapter 2.04 = Baetica, 2.05 = Lusitania, 2.06 =
  Tarraconensis), `catalogue_locality`, `editors_modern_name`, `province`.
* `place_type`: `city`, `river_mouth`, `cape`, `port`.
* `ptolemy_source`, `identification_source` (Pleiades ID and title, match method/confidence),
  `modern_coord_source`.
* `confidence`: `curated` (original 98); new rows:
  `certain` = gazetteer match on both ancient and modern name (Hotham `gaz-both`, high);
  `probable` = match on one name only (`gaz-anc` / `gaz-mod`) or hand-placed with high
  confidence (capes and river mouths, ~5 km);
  `uncertain` = hand-placed with medium confidence, or the gazetteer title itself carries `?`.
* `is_island` (Baliares / Pityusae, 6 rows) and `duplicate_of` (3 new rows at the same site
  and Ptolemaic position as an original city: Baelo river mouth -> BAELO, Calpe -> CARTAIA,
  Clodianus mouth -> EMPORIAE). Both are excluded from the registered datasets.

`roman_cities_98_catalogue_ids.csv` maps each original city to its catalogue ID (name similarity
+ modern distance to the gazetteer match + Ptolemaic distance to either recension; unique for
all 98, with diagnostics). Note: `PISORACA` maps to *Sisaraca* (2.06.52.03): the curated file uses
the Ptolemaic coordinates of Sisaraca for Pisoraca.

## Registered datasets (`src/config.py`, views built by `src/places.py`)

| Name | Rows | Content |
|---|---|---|
| `hispania_expanded` | 241 | 98 originals + 143 new mainland places (all confidence levels) |
| `hispania_expanded_certain` | 177 | 98 originals + 79 new cities with `confidence == certain` |
| `hispania_expanded_xi` | 241 | as `hispania_expanded`, every row with the Xi recension |

## Validation against the original 98

* Ptolemaic coordinates, share of the 96 comparable cities identical to each recension
  (to the minute): `muller98` 61 % Omega / 75 % Xi; `greacus98` 90 % / 51 %; `madrid98` 46 % / 82 %.
  The original editions are therefore not one recension each: `greacus98` is Omega-like,
  `madrid98` and `muller98` are closer to Xi. This is why the new rows use Xi.
* Modern coordinates of the originals vs Pleiades / Hotham: median 0.9 km, mean 1.5 km,
  max 17.2 km (IUNCARIA 17.2, BEDUNIA 13.4, INTERAMNIO FLAVIO 8.5, BARIA 8.1 km).

## Caveats

* Hotham's consistency check dropped one-name matches more than 300 km out of line with their
  neighbours on Ptolemy's map (21 worldwide), a mild selection on the residual that the models
  try to predict.
* Hotham states that the analysis code was prepared with AI (Claude) assistance and that he
  reviewed all results; the Pleiades positions are re-read here from the Pleiades dump.
* Capes and river mouths have hand-placed coordinates (~5 km) and no gazetteer entry.

## Hotham (2026) per-place errors (paper comparison)

`hotham2026_places_hispania.csv` (240 rows): the Hispania chapters (2.04-2.06) of Hotham's analysis
set `data/places.csv` (https://github.com/Tristan-Hotham/ptolemy, commit `03f01b6c`, CC BY 4.0;
paper doi:10.5281/zenodo.23882603), with his Omega/Xi coordinates, modern coordinates and
per-place great-circle errors of his fits (f0 as written, F1-F3 whole-oikoumene fits, f4 the
stretch of his Iberian map, shape its Helmert fit). Rebuild with `python scripts/fetch_hotham_places.py`.
Used only by the `paper_compare` stage, as reported figures (in sample, his modern coordinates).
