# Roman cities: from Ptolemy's coordinates to modern Hispania

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25027782.svg)](https://doi.org/10.5281/zenodo.25027782)

Ptolemy's *Geography* (c. 150 AD) lists the latitude and longitude of hundreds of places of Roman
Hispania. Read literally, his numbers put Spain about 1,200 km too far east and tilted. This
repository learns the correction from the places whose modern site is known, and says how much
to trust it for every city.

Everything is a [DVC](https://dvc.org) pipeline (`dvc.yaml`) driven by one `params.yaml`.

## What we do

0. **The data** - 241 places with a known modern site: 203 cities, 28 river mouths, 9 capes and 1
   port; the 98 curated cities of the original study (Müller) plus 143 places added from the
   expanded catalogue (`data/SOURCES_expanded.md`). Islands and duplicates are not used.
1. **The problem** - Ptolemy's raw coordinates against the real sites.
2. **Global linear correction** - one affine map for all of Hispania (the *baseline*, trained on
   the 98 curated cities). Optional *terrain prior*: after the prediction, move it to the most
   plausible nearby land site (cities sit on lower, flatter ground than average).
3. **Per-province maps** - one affine map per Ptolemaic province (Baetica, Lusitania,
   Tarraconensis), pooled towards the global map: the provinces are distorted differently.
4. **How much error is left** - *leave-one-out*: every city is predicted by a map fitted on all
   the other places. It measures how well a **new city in an area with known cities** is placed
   (not a region with no known places at all). Errors are measured on the 98 curated cities.
   Matrix: 2 data (98 cities / 241 places) x 2 models (one linear map / per province) x terrain
   prior or not.
5. **Where to trust** - every city gets an 80 % and a 90 % radius, a level (alta / media / baja)
   and a check of whether the real site fell inside. A short list of **suspect places** (error far
   above the rest) is produced for manual review.
6. **Final map** - the best method, as the mean of its leave-one-out maps (jackknife); their spread
   shows which parts of the corrected grid are stable and which depend on a few places.

## Results (leave-one-out, original 98 cities, error in km)

| Method | MAE | median | p90 | R² (2-D) | Δ vs baseline | Holm p |
|---|---:|---:|---:|---:|---:|---:|
| Ptolemy's raw numbers | 1224 | 1235 | 1349 | - | | |
| **Baseline**: one linear map, 98 cities | 68.1 | 62.3 | 124.2 | 0.944 | | |
| one linear map, 98 cities + terrain prior | 65.6 | 59.1 | 117.8 | 0.947 | -2.5 | 0.020 |
| one linear map, 241 places | 67.0 | 61.4 | 118.9 | 0.946 | -1.1 | 0.020 |
| **Reference**: one linear map, 241 places + terrain prior | 64.7 | 59.6 | 115.5 | 0.948 | -3.4 | 0.002 |
| per province, 98 cities | 64.5 | 55.7 | 126.1 | 0.946 | -3.5 | 0.016 |
| per province, 98 cities + terrain prior | 62.4 | 53.6 | 125.6 | 0.949 | -5.7 | 0.002 |
| per province, 241 places | 62.2 | 53.5 | 124.6 | 0.950 | -5.9 | <0.001 |
| **Best**: per province, 241 places + terrain prior | **59.7** | **50.5** | **114.7** | **0.954** | **-8.4** | **<0.001** |

Paired Wilcoxon per city against the baseline, Holm-corrected over the seven comparisons; full
table (also R² of latitude and longitude): `outputs/reports/results_E98.md` (after `dvc repro`).

**Read this plainly.** For a new place among known ones, everything helps a little and every
variant beats the baseline after Holm correction: more data (-1 km), the terrain prior (-2 to
-3 km) and above all one map per province (-3.5 to -6 km). Together they give the best method,
**per-province maps on 241 places + terrain prior: 59.7 km, 8.4 km (12 %) better than the
baseline**. The simple reference (one linear map + prior, 64.7 km) is shown next to it. All of
this is leave-one-out: it says nothing about a region with no known places, where a per-province
map has less to rest on (see the jackknife ellipses of figure 2b).

By place type (all places, leave-one-out; `outputs/reports/error_by_type.csv`), the best method
places cities at 66.9 km (n = 203), river mouths at 59.6 km (n = 28), capes at 70.0 km (n = 9)
and the one port at 44 km. River mouths and capes are not worse than cities; capes improve least
over the baseline (73.3 -> 70.0 km), but with nine of them the difference is noise.

The confidence radii are calibrated: the real site falls inside the 80 % circle for 82 % and
inside the 90 % circle for 92 % of the 241 places. The circle size ranks the errors only weakly
(Spearman 0.32), so use the level as a rough guide. Confident-learning style cleaning, Huber
weights, cleanlab, other thresholds and the all-Xi edition were tried earlier and are not in the
pipeline (history: `feat/clear-figures`, earlier `feat/hispania` commits).

## Robustness: a region with no known places (stages `cv_spatial`, `robustness_spatial`)

Leave-one-out stays the headline evaluation. As a robustness check only, the same eight methods
are re-run with **spatial-block CV**: 25 k-means blocks of the real sites (~150 km, 5-23 places),
each held out as a whole, so the nearest place a map may train on is a median 67 km away from a
curated city (26 km under leave-one-out). Original 98 cities, error in km
(`outputs/reports/spatial/results_spatial_E98.md`):

| Method | LOO MAE | spatial MAE | Δ vs baseline [95 % CI] | Holm p |
|---|---:|---:|---:|---:|
| **Baseline**: one linear map, 98 cities | 68.1 | 70.0 | | |
| one linear map, 98 cities + terrain prior | 65.6 | 67.4 | -2.6 [-4.6, -0.7] | 0.119 |
| per province, 98 cities | 64.5 | 69.6 | -0.4 [-4.6, +4.0] | 0.587 |
| per province, 98 cities + terrain prior | 62.4 | 67.0 | -2.9 [-7.6, +1.7] | 0.122 |
| one linear map, 241 places | 67.0 | 69.2 | -0.7 [-1.7, +0.2] | 0.587 |
| **Reference**: one linear map, 241 places + terrain prior | 64.7 | 67.1 | -2.9 [-5.0, -0.9] | 0.116 |
| per province, 241 places | 62.2 | 69.1 | -0.9 [-5.6, +4.1] | 0.493 |
| **Best** (LOO): per province, 241 places + terrain prior | 59.7 | 67.4 | -2.6 [-7.4, +2.5] | 0.124 |

In an empty region every method is 2-8 km worse than under leave-one-out, no variant is
significantly better than the baseline after Holm correction, the terrain prior keeps a small
gain (-2.6 to -2.9 km, unadjusted p 0.02-0.03) and the advantage of the per-province maps
disappears. The 90 % radii still cover 89-93 % of the curated cities.

## Is ~60 km near the floor? (stage `residuals`, figure `5_residuals`)

Leave-one-out residual vectors (real - predicted, km), 98 cities:

| | baseline | best |
|---|---|---|
| shift only (as in figure 1b) | 121.1 | 120.6 |
| the map | 68.2 | 59.8 |
| residual median / 90th percentile | 62 / 124 | 51 / 115 |
| vector Moran's I, real sites < 50 km apart (permutation p, 999) | 0.25 (p = 0.011) | 0.24 (p = 0.012) |
| Moran's I, 50-400 km | ~0 (150-200 km: p = 0.05) | ~0 (all p > 0.1) |
| map without prior + local IDW correction, 100 km (usable) | 68.1 -> 76.7 | 62.2 -> 65.5 |
| same, neighbours around the *real* site (oracle, not usable) | 68.1 -> 61.5 | 62.2 -> 55.9 |

Places closer than ~50 km share part of their error (semivariance there is about half of the
variance), but beyond that the residuals are uncorrelated. A local correction cannot use the
short-range part: the neighbours of an unknown site have to be found around its *predicted*
position, which is itself ~60 km off, and the correction then makes things worse (-2 to -11 km).
Even the oracle gains only 6-9 km. So for a map driven by Ptolemy's coordinates alone the error
is close to the floor; what remains is mostly place-by-place error in his numbers (copying,
rounding, wrong identifications).

## Figures (`outputs/figures/{paper,slides}`, see [docs/FIGURES.md](docs/FIGURES.md))

Every figure is drawn twice from the same data and code (`figures.styles` in `params.yaml`,
`src/figures/style.py`): `slides/` is the informative look described here (titles, captions and
notes inside the figure, shaded relief); `paper/` is journal artwork at final size (88 / 183 mm,
7 pt sans-serif, thin lines, panel labels, plain basemap, vector PDF with embedded fonts and
600 dpi PNG). `5_residuals` and `4_confidence` exist only in `slides/`.

`0_the_data` (place types) - `1_the_problem` - `2_the_correction` (leave-one-out predictions of
baseline, reference and best in the style of figure 1b) - `2b_the_grid` (warped grid with the
jackknife ~95 % ellipses) - `3_how_good` (leave-one-out error of every method) - `4_confidence`
(per-city circles, coverage, suspects; slides only) - `4_calibration` (observed against nominal
coverage, 50-99 %, of the circles and the global-Sigma ellipses; the paper figure) - `5_residuals` (is the error near the floor?). Arrows,
circles and ellipses are all drawn at true scale (equal-area map, 200 km bar on every map).

## Extension to the Roman Empire (`src/empire/`, [docs/EMPIRE.md](docs/EMPIRE.md))

The same question for Ptolemy's whole Roman world: 2,187 identified places in 13 regions (45
provinces), model `EmpireAffine` (empire -> region -> province pooling) plus a per-region terrain
prior, leave-one-**site**-out. Pooling per province and region cuts the mean error from 156 km
(one map for the empire) to **63.9 km** (median 47, p90 135, R2 0.94; Holm p < 0.001, all 13
regions improve). The 80 / 90 % radii cover 81.6 / 90.9 %. The Hispania pipeline is untouched; run
`dvc repro empire_test` (or `dvc repro empire_export` for the bundle) to rebuild everything.
Regions with too few places inside the Empire are not modelled and the page says so.

## Online calculator and Colab notebook (`calculator/`, `notebooks/`)

A static page (Leaflet, no server, no build step, no API keys) answers three questions, one tab each:

| Tab | Question | Answer |
|-----|----------|--------|
| **Where is this Ptolemy site?** | Ptolemy's longitude and latitude, in any notation (`7.5`, `7½`, `7 1/2`, `36 2/3`, `7 30'`, `7°30'`) | the modern position and the radius at 90 % confidence, the 80 / 90 % circles, the confidence level and the nearest known site |
| **Which Ptolemy site is this place?** | a modern position (type it or click on the map) | the candidate Ptolemy entries ranked by calibrated distance (the *candidate finder*; the default is the top 5) |
| **What would Ptolemy write here?** | a modern position | the *literal inverse*: the coordinates Ptolemy would have given, with the 90 % ellipse in his degrees |

Each tab shows only its own inputs, and the result comes first as **one plain sentence** (for example
*"Toletum (Ptolemy 10° E, 41° N) most likely lay at 40.191° N, 4.346° W, within about 119 km (90 % confidence)."*),
then the circle on the map; the detailed tables are collapsed below. The best method is the default;
the other methods, the terrain prior, the confidence level (80 / 90 %), the top-N and search space of the finder,
the province / region and the known places to compare with are under **Advanced options**. Under the
sentence, small buttons **Share** (a link that restores the tab, the inputs and the layers: `#tab=finder&mlat=..&mlon=..`),
**Ask an LLM** (builds a prompt; nothing is sent) and **Download** (the table as TSV). The map has a layer control
with the base maps and the overlays **Regions (68 % and 95 %)**, **Ptolemy's grid**, **Zone regions** and **Known sites**.

**Three data modes and the paper's method.** A switch at the top chooses **Hispania · 98** (the 98 curated
cities: the fit validated in the JCH paper, green badge), **Hispania · 241** (all known places of Hispania) or
**Roman Empire · 13 regions** (regions automatic from the nearest known places, or chosen by hand); the last two
are extensions that the paper has not validated (amber badge). In every mode the default is the method of the
paper: the order-1 affine map, the zone-wise covariance (shrunk local covariance of the 25 nearest
leave-one-out residuals) scaled to the 68 % and 95 % conformal regions (1.58σ and 2.68σ for the 98), drawn
as ellipses; the finder ranks entries by the
Mahalanobis distance *d* with *P* = exp(−*d*²/2). Orders 2 and 3 and the circle methods of earlier versions
(per province pooled, terrain prior) are under **Other models** (comparison). An optional **Correct with
neighbours (kriging)** applies the paper's GLS map plus kriging of residuals at the predicted position, with its
own leave-one-out error. The stages `export_paper_calculator` and `empire_export_paper_calculator`
(`src/paper_calculator.py`) write `calculator/paper_models.json` and `calculator/empire/paper_models.json`;
the refit of the 98 must reproduce the paper's numbers, and `tests/test_paper_calculator.py` requires
`calculator/check_paper.js` (the JavaScript of the paper method) to match Python and the paper.

![The calculator: tabs, one-sentence answer, circle, Ptolemy's grid](docs/img/calculator_forward.png)

**Ptolemy's grid.** The layer draws Ptolemy's meridians (2-21 deg) and parallels (35-46 deg) every 1 deg
(or ½ deg; thick and labelled every 5 deg) where the selected method puts them, for **every method** and in
both modes; it follows the methods ticked in the advanced options (two methods draw two grids, in their colours)
or the finder's method. It is the grid of figure `2b_the_grid`, computed in the browser from `models.json` (no
extra asset): a single linear map gives one grid; a per-province method draws each province's map only inside
that province's region (the Voronoi cell of its nearest known site, on land, inside the outline of the peninsula),
so grids break at the borders. In empire mode each **modelled** region is drawn within its own extent (floor / ceil
of its places' coordinates), with the province map of the nearest place of the region, and only within 100 km of the
convex hull of its known sites; regions that are not modelled get no grid. The lines are the final maps before
the terrain prior (the figures draw the mean of the leave-one-out maps, which is practically the same).
`Calculator.ptolemy_grid(method, step)` and `EmpireCalculator.ptolemy_grid(...)` return the same polylines in
Python (`src/grid.py`; the Colab notebook draws them with folium), and `tests/test_grid.py` requires that (a) every
drawn point is the forward map of its Ptolemy node (and, for the best method, the final model of the pipeline), (b) the
clipping rules hold, (c) the constants are those of the figures, (d) JavaScript (`calculator/check_grid.js`) reproduces
Python to 1e-6 degrees.

![Ptolemy's grid for the baseline (orange) and the best method (green)](docs/img/calculator_grid.png)

**Base maps** (layer control; the first one is the default; the others stay selectable):

- *Roman Empire (DARE)*: [Digital Atlas of the Roman Empire](https://dh.gu.se/dare/), Johan Åhlfeldt,
  Centre for Digital Humanities, University of Gothenburg, tiles `https://dh.gu.se/tiles/imperium/{z}/{x}/{y}.png`
  (zoom 4-11), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- *Ancient world (CAWM / AWMC)*: [Consortium of Ancient World Mappers](https://cawm.lib.uiowa.edu/) tiles
  `https://cawm.lib.uiowa.edu/tiles/{z}/{x}/{y}.png` (zoom 1-11), the successor of the Ancient World Mapping Center
  (AWMC) map tiles (the old `awmc.unc.edu` / Mapbox endpoints are gone), hosted by the University of Iowa Libraries,
  CC BY 4.0. Their TLS certificate chain is incomplete, which is fine in browsers.
- *OpenStreetMap*, *Esri World Shaded Relief* and *OpenTopoMap* (modern). Every layer shows its attribution on the map and in the page footer.

Run it locally:

```bash
python -m http.server 8000 -d calculator      # then open http://localhost:8000
```

How it is built:

| File | Role |
|------|------|
| `calculator/models.json` | final maps (global + per province), radii models, 241 places with their leave-one-out positions |
| `calculator/prior_grid.bin` | terrain prior as a `uint8` raster (0.01 deg, ~1 km, 0 = sea; 1.2 MB, 0.47 MB gzipped) so it runs in the browser |
| `calculator/calc.js` | the arithmetic (angles, UTM, maps, radii, prior); same code in the browser and in Node |
| `calculator/index.html`, `app.js`, `style.css` | the page (tabs, one-sentence answer, layer control); Leaflet is bundled in `vendor/` |
| `src/grid.py`, `calculator/check_grid.js` | Ptolemy's grid (`Calculator.ptolemy_grid`, `calc.js` `ptolemyGrid`); `tests/test_grid.py` (in stage `empire_test`) |
| `calculator/reference_predictions.json` | Python predictions that JavaScript must reproduce |
| `src/calculator.py`, `src/export_calculator.py` | Python twin of `calc.js`; DVC stage `export_calculator` writes the bundle |
| `calculator/empire/` | Roman Empire bundle, loaded lazily by the page: `models.json` (0.84 MB, per-region pooled maps, radii, region / province rule), `prior_grids.bin` (1.29 MB, one `uint8` raster of 0.05 deg per region), `reference_predictions.json` |
| `src/empire/calculator.py`, `src/empire/export.py`, `calculator/check_empire.js` | Python twin and JS check of the empire mode; stage `empire_export` |
| `calculator/candidates.json`, `calculator/empire/candidates.json` | candidate finder: compact predictions of every catalogue entry per method (82 kB / 675 kB; 28 / 218 kB gzipped), identifications, LOO validation |
| `src/candidates.py`, `src/export_candidates.py`, `src/empire/export_candidates.py`, `calculator/check_candidates.js` | finder, literal inverse and LLM prompt (Python twin of the block in `calc.js`); stages `export_candidates`, `empire_export_candidates` |

All the files above are versioned in git (about 0.7 MB) and rebuilt by `dvc repro export_calculator`.
`tests/test_calculator.py` runs `node calculator/check.js` and requires that JavaScript matches
Python on all 241 places within 0.01 km (map, radii, confidence level and prior, with the known
province and with the province assigned by the rule). The test is skipped when Node is not installed.
The page has a **Hispania / Roman Empire** switch (`#mode=empire`). In empire mode the region and
province are detected from the 5 nearest known places (98 % / 94 % of the 2,187 places recovered
leaving each out) and can be chosen by hand; points that fall in a region that is not modelled get
an explicit message instead of a number. `tests/test_empire_calculator.py` requires JavaScript to match
Python on all 2,187 places.

**Province of a new point.** The maps per province need a province. A point gets the province of the
majority of its 5 nearest known places in Ptolemy's frame (longitude scaled by cos 40 deg; ties go
to the closest). Left out one at a time, the rule recovers the province of 93 % of the 241 places. The
user can also choose the province by hand.

**Approximations in the browser.**
- The terrain prior uses a precomputed 0.01 deg (~1 km) raster (nearest cell) instead of the 230 m DEM:
  over the 241 places the estimate differs from the full-resolution prior by 0.07 km (median) and
  0.5 km (best method) to 0.9 km (reference) on average. About 8 places differ by more than 5 km, all
  predicted on the Strait of Gibraltar, the Cantabrian coast or similar narrow coasts (up to 19 km for
  the best method and 39 km for the reference). That is not a resolution effect (the 2 km raster gave the
  same figures): the posterior mean of a bimodal land distribution (Spain / Morocco) moves a lot for
  a small change of weights. The in-sample error is the same within 0.12 km
  (`outputs/calculator/metrics.json`).
- Radii use the nearest 5 training places; where several are at exactly the same distance (Ptolemy's
  coordinates are on a grid of twelfths of a degree) the lowest index is taken, while the pipeline's
  k-d tree picks any: 2 of 241 places differ by up to 13 km in their radius.
- A free point is treated as a curated place without recension gap.

**Candidate finder (modern site -> Ptolemy entries).** Step 3 of the page (or a click on the map) takes
a modern latitude / longitude and asks the opposite question: *which entries of the Geography could
this site be?* Every entry of the catalogue with coordinates, identified or not
(`data/ptolemy_catalogue_points.csv`, built by `scripts/build_ptolemy_catalogue.py` from Graßhoff &
Defaux, Hotham and Pleiades), is converted with each method (prior included) by the stage
`export_candidates` (`calculator/candidates.json`, 508 entries of Book II 4-6, 264 of them without an
identification; 82 kB, 28 kB gzipped). The entries are ranked by the **smallest calibrated level**
whose circle contains the site (`models.json` now carries the conformal quantile of every level
1-99 %, `cal_q`; ranking by distance / radius is the same order). The table gives the entry, Ptolemy's
coordinates in twelfths, the predicted position, the distance, the level, inside 80 / 90 %, the
current identification and its Pleiades link; the map shows the ranked markers and the 90 % circles of
the top 5. Search among settlements and ports (default) or all point features.

Leave-one-out validation (`outputs/calculator/candidates/metrics.json`, `ranks.csv`): for each of the
241 known places the true entry is placed with its leave-one-out position, any other listing of the
same site is dropped, and its rank among all entries is recorded.

| Method (Hispania) | Space | Rank 1 | Top 5 | Top 10 | Median rank | True entry in 80 / 90 % |
|---|---|---|---|---|---|---|
| Baseline | settlements, ports (203 places, 442 entries) | 11.8 % | 38.9 % | 61.1 % | 7 | 78.8 / 89.2 % |
| Linear + prior | settlements, ports | 11.3 % | 35.0 % | 57.6 % | 9 | 81.3 / 90.6 % |
| Per province + prior | settlements, ports | **12.8 %** | **39.4 %** | **62.6 %** | 8 | 79.8 / 90.6 % |
| Per province + prior | all point features (241 places, 508 entries) | 14.9 % | 37.3 % | 61.4 % | 8 | 81.7 / 91.7 % |

Chance alone would put the true entry in the top 10 about 2 % of the time (10 / 442). A rank is a
*hypothesis*: with 90 % circles of about 100-160 km, ten or more entries are usually compatible with a site, so the
finder narrows the search, it does not identify. Province of the site for the inverse: majority of
the 5 nearest known sites in the modern frame (right for 93.4 % of the 241 places left out).

**Literal inverse (modern -> Ptolemy's coordinates).** The affine part of each method is solved for
Ptolemy's longitude and latitude (global map, or the map of the province chosen by the rule above or by
hand), in decimals and in fractions rounded to 1/12 degree (`7½ ¼`, `38⅓ 1/12`). **No terrain prior:** the
prior moves an estimate to the most city-like ground nearby and is many-to-one, so it cannot be undone;
the page says so. The uncertainty is the method's 90 % circle carried back through the inverse map, an
ellipse in Ptolemy's degrees (half-widths in longitude and latitude, semi-axes and tilt).
`tests/test_candidates.py` checks inverse(forward(x)) == x for every known place and method.

**Ask an LLM.** A button builds a self-contained prompt from what is on screen (conversion, candidates,
inverse), the leave-one-out errors and coverage of the methods, the nearest known sites with Pleiades
links and the sources, with rules that ask the assistant to rely only on those data, not to invent
identifications or references, to state the uncertainty and to end with what to verify. There is no API
call, key or backend: *Copy prompt*, a collapsible preview, and *Open in ChatGPT* /
*Open in Claude* (`https://chatgpt.com/?q=...`, `https://claude.ai/new?q=...`) only when the encoded prompt
fits in 8,000 characters of URL (the finder's default top 5 fits; longer ones, e.g. the top 10, must be
copied). `Calculator.llm_prompt(...)` in Python and the notebook build the same text; the tests require
JavaScript and Python prompts to be identical.

Python:

```python
from roman_cities.calculator import Calculator
calc = Calculator.load()
calc.find_candidates(37.716, -5.743, "best", n=10)      # ranked DataFrame
calc.inverse(37.716, -5.743)                             # one row per method
print(calc.llm_prompt(ptolemy=(7.5, 40.3333), modern=(37.716, -5.743)))
```

**Publishing it with GitHub Pages.** `.github/workflows/pages.yml` deploys `calculator/` on every push
to `main` that touches it. Enable it once: repository **Settings -> Pages -> Build and deployment ->
Source = GitHub Actions** (free for public repositories). The page is then at
`https://samtzai.github.io/roman_cities/`.

**Colab.** `notebooks/ptolemy_calculator_colab.ipynb`
([open in Colab](https://colab.research.google.com/github/samtzai/roman_cities/blob/main/notebooks/ptolemy_calculator_colab.ipynb))
installs the package from GitHub (`pip install git+https://github.com/samtzai/roman_cities.git@<branch>`; the
wheel ships `calculator/models.json`, `prior_grid.bin`, `candidates.json` and `calculator/empire/`), lets you enter coordinates and tick methods,
plots them on a folium map, compares with a known place, batch-converts a CSV, runs the candidate
finder and the literal inverse for a modern site, draws Ptolemy's grid per method (`calc.ptolemy_grid`) and builds the *Ask an LLM* prompt (both modes). To try another branch
set `BRANCH` in its first code cell and replace `main` in the badge link.

## How to cite

If you use this software, please cite both the paper and the software.

The paper is on arXiv ([2612.16494](https://arxiv.org/abs/2612.16494)); the software (code, the data
of the 241 places and the online calculator) is archived on Zenodo, DOI
[10.5281/zenodo.25027782](https://doi.org/10.5281/zenodo.25027782):

> Romera, J. M., Álvarez, I., & Picón, A. (2026). Assessing the positional uncertainty of
> Ptolemy's Hispania: calibrated error ellipses. arXiv:2612.16494.
> https://doi.org/10.48550/arXiv.2612.16494

> Picón, A., Romera, J.M., Álvarez, I. (2026). Ptolemy's Hispania: code, data and calculator for
> locating Roman towns with conformal uncertainty regions (Version 1.0.0) [Software]. Zenodo.
> https://doi.org/10.5281/zenodo.25027782. Code: https://github.com/samtzai/roman_cities;
> calculator: https://samtzai.github.io/roman_cities/

GitHub's *Cite this repository* button reads [`CITATION.cff`](CITATION.cff); Zenodo reads
[`.zenodo.json`](.zenodo.json).

```bibtex
@misc{Romera2026Ptolemy,
  author        = {Romera, Jes{\'u}s M. and {\'A}lvarez, Irantzu and Pic{\'o}n, Artzai},
  title         = {Assessing the positional uncertainty of {Ptolemy}'s {Hispania}: calibrated error ellipses},
  year          = {2026},
  eprint        = {2612.16494},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DL},
  doi           = {10.48550/arXiv.2612.16494},
  url           = {https://arxiv.org/abs/2612.16494}
}

@software{Picon2026RomanCities,
  author    = {Pic{\'o}n, Artzai and Romera, Jes{\'u}s M. and {\'A}lvarez, Irantzu},
  title     = {{Ptolemy's} {Hispania}: code, data and calculator for locating {Roman} towns with conformal uncertainty regions},
  year      = {2026},
  version   = {1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25027782},
  url       = {https://doi.org/10.5281/zenodo.25027782}
}
```

## Run

```bash
uv sync                   # python 3.12, dvc, ruff, pytest (uv.lock is versioned)
make repro                # = uv run dvc repro : data, folds, experiments, report, figures, final model
make test lint
dvc repro empire_test     # Roman Empire extension (pipeline outputs + calculator, JS vs Python)
dvc metrics show          # baseline / reference / best, confidence coverage
```

**Note on `dvc.lock` (v1.0.0).** The outputs committed in `outputs/`, `calculator/` and the paper
tables were regenerated stage by stage for v1.0.0 (paper stages, identification, calculators) and are
checked by the tests, but `dvc.lock` was not rewritten: a full `dvc repro` of the 45 stages
(including the geodata download, the cross-validation experiments and the Empire calculator) takes
well over 20 minutes, so `dvc status` reports the stages as changed. Run `dvc repro` to reconcile it.

Geodata (land mask + DEM, ~50 MB) is downloaded once by the stage `download_geodata`.
Design and conventions: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), [AGENTS.md](AGENTS.md).

Predict with the final model:

```python
from src.inference import InferenceModel
model = InferenceModel.from_folder("outputs/final")
model.predict(df, apply_prior=True)   # df with Ptolemy_Lat, Ptolemy_Lon (+ province)
```
