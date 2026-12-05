# Extension to the Roman Empire (`src/empire/`, branch `feat/empire`)

The Hispania pipeline (README) learns one affine correction per province from 241 places. This
extension asks the same question for **Ptolemy's whole Roman world**: 2,187 identified places in
13 regions, evaluated with leave-one-**site**-out. The Hispania stages and results are untouched;
everything new lives in `src/empire/`, the `empire_*` stages of `dvc.yaml` and the `empire:`
block of `params.yaml`.

## Data (`data/ptolemy_oikoumene_places.csv`, [sources](../data/SOURCES_empire.md))

2,428 identified point features of the *Geography* 2.2-7.4 (Graßhoff & Defaux 2019 coordinates,
Hotham 2026 identifications, Pleiades / DARE modern coordinates). `scripts/build_empire_places.py`
assigns every catalogue chapter to a **province**, to one of Ptolemy's 26 regional maps (the
**region**: Iberia, Gaul, Asia Minor…) and to a status *inside / partial / outside* the Roman Empire
around AD 150.

**Viability rule** (`empire.viability`): a province is modelled if it is inside or partly inside the
Empire, and a region if at least 40 of its places remain. Result: **13 of 26 regions, 45 provinces,
2,187 of 2,428 places**. Not modelled (`outputs/empire/data/excluded.csv`, 241 places in 13 regions): ten regions that lie
outside the Empire (India, Central Asia, Persia, Arabia, Asiatic Sarmatia, inner Libya, Taprobane…) and
Germany, Caucasus / Armenia and Sarmatia / Crimea, which keep fewer than 40 places. Parts of modelled
regions that lie outside the Empire (Caledonia, Hibernia, Mesopotamia east of the Euphrates) are not
modelled either.

Confidence of an identification (`certain` 62 %, `probable` 30 %, `uncertain` 8 %) is carried through
to the radii (`low_conf` feature).

## Model (`src/empire/model.py`, `projection.py`)

`EmpireAffine` generalises the Hispania maps to a hierarchy **empire → region → province**:

- empire: one affine map `[lon, lat] = [1, ptol_lon − 15, ptol_lat − 38] @ B`;
- region: an affine map fitted in the region's own **LAEA projection** (km; centre = region centroid
  rounded to 1°), ridge penalty on the slopes towards the empire map expressed in that projection;
- province: same, towards its region.

Intercepts are never penalised; a region / province with fewer than 15 / 8 training places uses its
parent. Models compared (`empire.experiments.model`): `global` (baseline), `region`, `province_pooled`,
each with and without the terrain prior.

**Terrain prior** (`src/empire/prior.py`, `geo.py`): as `src/site_prior.py` but learned per region
(land mask + DEM z7, KDE of elevation and slope at the region's training sites against random land
points, residual σ of the region, 75 km / 5 km grid). **Confidence** is the same normalised
split-conformal `CityUncertainty` as for Hispania.

## Evaluation

Leave-one-site-out: `site_id` groups entries within 3 km (the same place listed twice), 2,097 folds.
Anything fitted (maps, radii, prior) uses the training fold only. Paired per-place Wilcoxon against
the baseline, Holm-corrected over the whole family (`outputs/empire/reports/paired_tests.csv`).

| Model | Mean (km) | Median | p90 | R² (km) | Δ mean vs baseline |
|---|---:|---:|---:|---:|---:|
| global (baseline) | 156.0 | 129.0 | 283.7 | 0.698 | |
| global + prior | 152.8 | 127.0 | 284.8 | 0.703 | −3.3 |
| region | 74.9 | 60.8 | 141.7 | 0.924 | −81.1 |
| region + prior | 72.2 | 57.0 | 141.0 | 0.926 | −83.9 |
| province_pooled | 64.8 | 48.8 | 135.0 | 0.936 | −91.3 |
| **province_pooled + prior (best)** | **63.9** | **47.0** | **134.9** | **0.937** | **−92.1** |

All comparisons have Holm p < 0.001 (best vs baseline: 88 % of the places improve; all 13 regions are
significant). The radii built for 80 % / 90 % cover 81.6 % / 90.9 % of the places (leave-one-site-out).

| Region | n | baseline | one map per region | best | gain |
|---|---:|---:|---:|---:|---:|
| Greece | 296 | 105 | 50 | 34 | 68 % |
| Sardinia and Sicily | 101 | 132 | 38 | 38 | 71 % |
| Cyprus, Syria, Mesopotamia | 193 | 79 | 64 | 46 | 42 % |
| Dacia, Moesia, Thrace | 84 | 180 | 58 | 51 | 72 % |
| Asia Minor | 372 | 133 | 69 | 55 | 58 % |
| Alps and Danube | 104 | 168 | 84 | 59 | 65 % |
| Mauretania | 56 | 283 | 100 | 68 | 76 % |
| Iberia | 249 | 211 | 75 | 69 | 67 % |
| Cyrenaica and Egypt | 129 | 191 | 79 | 69 | 64 % |
| Italy and Corsica | 296 | 117 | 78 | 73 | 37 % |
| Gaul | 134 | 136 | 104 | 94 | 31 % |
| Roman Africa | 91 | 368 | 130 | 123 | 67 % |
| British Isles | 82 | 246 | 128 | 128 | 48 % |

Roman Africa, the British Isles and Mauretania are the weakest: the data are a thin or tilted coastal
strip, so the affine map is poorly determined across the strip (large jackknife ellipses in
`2b_the_grid`). Italy and Gaul gain least (37 % and 31 %). The Iberia number (69 km) is not the Hispania paper's number
(different data: 249 places from the common sources, Xi recension, no curated subset, grouped folds).

**Caveats.** Identifications are Hotham's and Graßhoff & Defaux's and are not all certain (error by
identification: `certain` 63 km, `uncertain` 61 km, i.e. no relation: the error is not driven by the
identification quality we can measure). Leave-one-out measures a new place among known ones of the same
region. 107 modern coordinates come from DARE (CC BY-SA).

## Figures (`outputs/empire/figures`, stage `empire_figures`)

`0_the_data` (place types) · `1_coverage` · `2_the_correction` (baseline vs best, six regions, arrows
predicted → real site) · `2d_correction_all_regions` · `2a_error_map` · `2b_the_grid` (Ptolemy's
graticule warped by the best map, drawn where there are data, with true-size 2 SE jackknife ellipses) ·
`3_how_good` · `4_confidence`. All maps are equal-area, with a scale bar in km.

## Stages

`empire_download_geodata` → `empire_prepare` → `empire_splits` → `empire_cv@{global,region,province_pooled}`
→ `empire_aggregate` → `empire_figures` / `empire_export` → `empire_export_candidates` → `empire_test`. `dvc repro empire_test` runs
all of them (about 10 minutes on 8 cores; the geodata download is the only network step).

## Calculator (`calculator/empire/`)

The same page as for Hispania has a **Hispania | Roman Empire** switch. In empire mode:

- the **region and province** of a new point are the majority of its 5 nearest known places in Ptolemy's
  frame (longitude × cos 40°); left out one at a time the rule finds the region of 98.0 % and the province
  of 94.0 % of the 2,187 places. It can be overridden by hand (region, province). Known places of the
  regions that are **not modelled** take part in the vote, so a point that falls there is reported as
  *not modelled* (with the reason) instead of forced into a wrong region;
- the list of not modelled regions is on the page; a world basemap (OSM / Esri relief / OpenTopoMap)
  is used and the 13 modelled regions can be outlined.

Bundle (`dvc repro empire_export`): `models.json` (maps, radii, 2,187 places with their LOO positions,
241 not modelled places for the rule), `prior_grids.bin` (one 0.05° `uint8` raster per region, 0 = sea) and
`reference_predictions.json`. `calc.js` has an `EmpireCalculator` that mirrors `src/empire/calculator.py`;
`tests/test_empire_calculator.py` runs `node calculator/check_empire.js` and requires the two to agree
within 0.01 km on all 2,187 places for the 3 methods, with the known region / province, with the rule
and with the region chosen by hand. Sizes: see `outputs/empire/calculator/metrics.json`
(`bundle_bytes`); the page loads the empire bundle only when the switch is used.

Approximations in the browser: the prior uses a 5 km raster per region (mean difference from the
full-resolution prior ≈ 1.2 km, median 0.6 km; a few places on narrow coasts differ by tens of km,
as in Hispania); radii differ for places with ties in the 5-nearest-neighbour query (Ptolemy's
coordinates are on a grid), which affects 36–38 radii by more than 0.01 km.

### Ptolemy's grid (calculator layer, `src/grid.py`)

The layer **Ptolemy's grid** of the empire mode draws, for the selected method, the graticule of figure
`2b_the_grid` (`src/empire/figures.py`) region by region, as in the figure: lines every 1 deg (or ½ deg; thick every 10 deg)
over the extent of the region's places (floor / ceil of their Ptolemy coordinates), sampled every 0.1 deg; the
province of a node is that of the nearest place of the region in Ptolemy's frame, and the line is kept only within
`HULL_KM` = 100 km of the convex hull of the region's sites (in the region's LAEA frame). Only the 13 modelled regions are
drawn: the regions without a modelled province (inner Libya, Asiatic Sarmatia, ...) get no grid, and the partly modelled
ones (e.g. Cyprus-Syria-Mesopotamia) only their modelled provinces' places. The lines are computed in the browser from
`models.json` (no new asset) with the final maps (before the terrain prior); `EmpireCalculator.ptolemy_grid` is the Python
twin and `tests/test_grid.py` checks the nodes against the forward map, the 100 km rule, the modelled regions and JavaScript
against Python. Labels (Ptolemy's degrees) appear from zoom 5.

![Ptolemy's grid, empire mode, best method](img/calculator_grid_empire.png)

### Candidate finder, literal inverse and Ask an LLM (stage `empire_export_candidates`)

The finder, the inverse and the prompt of the Hispania page (see the README) work in empire mode:

- **Catalogue:** the 4,081 point entries of the 45 modelled provinces (settlements, ports, capes, river
  mouths…; islands left out, they are areas), 1,894 of them without an identification, converted with
  each method (`calculator/empire/candidates.json`, 675 kB, 218 kB gzipped). Default search space:
  settlements and ports (3,395 entries).
- **Region / province of a modern site:** majority of its 5 nearest identified places in the modern frame,
  including the 241 identified places of regions that are not modelled; right for 91.0 % of the 2,187
  places left out. A site that falls among not modelled places gets no candidates and no inverse
  (e.g. northern India), with the reason.
- **Inverse:** the global map in degrees, or the region / province map in the region's equal-area (LAEA)
  frame, solved for Ptolemy's coordinates; the 90 % circle carried back gives the ellipse. No prior.

Leave-one-site-out validation (`outputs/empire/calculator/candidates/metrics.json`, `ranks.csv`; the true
entry at its LOO position, other listings of the same site dropped):

| Method | Space | Rank 1 | Top 5 | Top 10 | Median rank | True entry in 80 / 90 % |
|---|---|---|---|---|---|---|
| One map for the empire | settlements, ports (1,927 places, 3,395 entries) | 1.0 % | 9.0 % | 17.6 % | 34 | 83.3 / 91.7 % |
| One map + prior | settlements, ports | 1.1 % | 8.8 % | 18.0 % | 33 | 81.6 / 91.0 % |
| Per province, pooled + prior | settlements, ports | **10.7 %** | **41.1 %** | **64.0 %** | 7 | 83.2 / 92.5 % |
| Per province, pooled + prior | all point features (2,187 places, 4,081 entries) | 9.6 % | 37.0 % | 59.4 % | 8 | 83.2 / 92.7 % |

Chance would give about 0.3 % in the top 10 (10 / 3,395). By region (best method, settlements and ports,
top 10): Dacia–Moesia–Thrace 84 %, Cyrenaica and Egypt 81 %, Cyprus–Syria–Mesopotamia 77 %, Sardinia and Sicily
77 %, Gaul 74 %, Mauretania 73 %, Greece 70 %, Alps and Danube 68 %, British Isles 62 %, Iberia 61 %,
Asia Minor 60 %, Italy and Corsica 41 % (dense: many entries within one radius), Roman Africa 36 %.
The single global map ranks far worse (its errors are about 2.5 times larger: 156 vs 64 km), which is why
the finder defaults to the best method.

`tests/test_candidates.py` (run by `empire_test`) requires JavaScript to reproduce the stored predictions
(99.5 % of entries within 0.02 km; the rest are prior raster edges and 5-NN ties), the same ranking, the same
inverse and identical prompts, and inverse(forward(x)) == x.

## Citation

The empire extension is part of the same software: cite the software and (for the method) the
Hispania paper, as in `CITATION.cff`. There is no separate empire paper yet.
