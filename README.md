# Roman cities: from Ptolemy's coordinates to modern Hispania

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
pipeline (history: `feat/clear-figures`, earlier `clean/dev` commits).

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

## Figures (`outputs/figures`, see [docs/FIGURES.md](docs/FIGURES.md))

`0_the_data` (place types) - `1_the_problem` - `2_the_correction` (leave-one-out predictions of
baseline, reference and best in the style of figure 1b) - `2b_the_grid` (warped grid with the
jackknife ~95 % ellipses) - `3_how_good` (leave-one-out error of every method) - `4_confidence`
(per-city circles, coverage, suspects) - `5_residuals` (is the error near the floor?). Arrows,
circles and ellipses are all drawn at true scale (equal-area map, 200 km bar on every map).

## Run

```bash
uv sync                   # python 3.12, dvc, ruff, pytest (uv.lock is versioned)
make repro                # = uv run dvc repro : data, folds, experiments, report, figures, final model
make test lint
dvc metrics show          # baseline / reference / best, confidence coverage
```

Geodata (land mask + DEM, ~50 MB) is downloaded once by the stage `download_geodata`.
Design and conventions: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), [AGENTS.md](AGENTS.md).

Predict with the final model:

```python
from src.inference import InferenceModel
model = InferenceModel.from_folder("outputs/final")
model.predict(df, apply_prior=True)   # df with Ptolemy_Lat, Ptolemy_Lon (+ province)
```
