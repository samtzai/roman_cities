# Roman cities: from Ptolemy's coordinates to modern Hispania

Ptolemy's *Geography* (c. 150 AD) lists the latitude and longitude of hundreds of places of Roman
Hispania. Read literally, his numbers put Spain about 1,200 km too far east and tilted. This
repository learns the correction from the places whose modern site is known, and says how much
to trust it for every city.

Everything is a [DVC](https://dvc.org) pipeline (`dvc.yaml`) driven by one `params.yaml`.

## What we do

1. **The problem** - Ptolemy's raw coordinates against the real sites.
2. **Global linear correction** - one affine map for all of Hispania (the *baseline*, trained on
   the 98 curated cities). Optional *terrain prior*: after the prediction, move it to the most
   plausible nearby land site (cities sit on lower, flatter ground than average).
3. **Per-province view** - one affine map per Ptolemaic province (Baetica, Lusitania,
   Tarraconensis), pooled towards the global map. The warped grid shows that the provinces are
   distorted differently.
4. **How much error is left** - two honest tests, both measured on the same 98 curated cities:
   *leave-one-out* (a new city among known ones) and *spatial blocks* (a whole region with no known
   city). Data: the 98 curated cities, or all 241 places (+143 new ones, see
   `data/SOURCES_expanded.md`).
5. **Where to trust** - every city gets an 80 % and a 90 % radius, a level (alta / media / baja)
   and a check of whether the real site fell inside. A short list of **suspect places** (error far
   above the rest) is produced for manual review.
6. **Final map** - the mean of the leave-one-out maps (jackknife); their spread shows which parts
   of the corrected grid are stable and which depend on a few places.

## Results (original 98 cities, average error in km; R² of the 2-D position)

| Method | Leave-one-out | Spatial blocks |
|---|---|---|
| Ptolemy's raw numbers | 1224 | 1224 |
| **Baseline**: linear, 98 cities | 68.1 (R² 0.944) | 70.0 (0.941) |
| linear, 98 cities + terrain prior | 65.6 | 68.2 |
| **Recommended**: linear, 241 places + terrain prior | 64.7 (R² 0.948) | 67.6 (0.943) |
| per province (pooled), 241 places + terrain prior | 59.7 (0.954) | 71.4 (0.935) |
| per province (pooled), 98 cities + terrain prior (lowest spatial error) | 62.4 | 66.7 |

Full table with median, 90th percentile, R² (lat, lon, 2-D) and paired Wilcoxon + Holm tests:
`outputs/reports/results_E98.md` (after `dvc repro`).

**Read this plainly.** Against the baseline, after Holm correction:

* **leave-one-out**: every variant is better (more data, terrain prior, province maps: -1 to -8 km,
  all significant) - when a city has neighbours, the extra information helps;
* **spatial blocks**: no variant is significantly better (best -3 km, Holm p = 0.44), and the
  per-province maps on 241 places are *worse* (+1 to +2 km): with no neighbours they overfit.

So the differences between the good methods are small compared with the ~65 km error. We
recommend the simple one: **one linear map + terrain prior**. The automatic "best" (lowest spatial
error) is reported next to it and is within noise of the recommendation.

The confidence radii are calibrated: the real site falls inside the 80 % circle for 81 % and inside
the 90 % circle for 90 % of the places (both tests). The circle size ranks the errors only weakly
(Spearman 0.32 under leave-one-out, none under spatial blocks), so use the level as a rough guide.
Confident-learning style cleaning (dropping places with an out-of-fold error far above the rest),
Huber weights, cleanlab, other thresholds and the all-Xi edition were tried and gave no robust
gain; they are not in the pipeline (history: `feat/clear-figures`, early `clean/dev` commits).

## Is ~65 km near the floor? (stage `residuals`, figure `5_residuals`)

Leave-one-out residual vectors (real - predicted, km), 98 cities:

| | baseline | recommended |
|---|---|---|
| shift only (as in figure 1b) | 121.1 | 120.6 |
| the map | 68.2 | 64.8 |
| residual median / 90th percentile | 62 / 124 | 60 / 116 |
| vector Moran's I, real sites < 50 km apart (permutation p, 999) | 0.25 (p = 0.011) | 0.28 (p = 0.006) |
| Moran's I, 50-400 km | ~0 (150-200 km: p = 0.05) | ~0 (150-200 km: p = 0.009, 8 bins tested) |
| map without prior + local IDW correction, 100 km (usable) | 68.1 -> 76.7 | 67.0 -> 69.7 |
| same, neighbours around the *real* site (oracle, not usable) | 68.1 -> 61.5 | 67.0 -> 58.7 |

Places closer than ~50 km share part of their error (semivariance there is about half of the
variance), but beyond that the residuals are uncorrelated. A local correction cannot use the
short-range part: the neighbours of an unknown site have to be found around its *predicted*
position, which is itself ~65 km off, and the correction then makes things worse (-3 to -10 km).
Even the oracle gains only ~9 km. So for a map driven by Ptolemy's coordinates alone the error is
close to the floor; what remains is mostly place-by-place error in his numbers (copying,
rounding, wrong identifications).

## Figures (`outputs/figures`, see [docs/FIGURES.md](docs/FIGURES.md))

`1_the_problem` - `2_the_correction` (warped grid, jackknife stability, held-out errors) -
`3_how_good` (leave-one-out vs spatial blocks) - `4_confidence` (per-city circles, coverage,
suspects) - `5_residuals` (is the error near the floor?). Arrows and circles are drawn at true
scale (equal-area map, 200 km bar on every map panel); only the jackknife ellipses are magnified.

## Run

```bash
uv sync                   # python 3.12, dvc, ruff, pytest (uv.lock is versioned)
make repro                # = uv run dvc repro : data, folds, experiments, report, figures, final model
make test lint
dvc metrics show          # baseline / recommended / best, confidence coverage
```

Geodata (land mask + DEM, ~50 MB) is downloaded once by the stage `download_geodata`.
Design and conventions: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), [AGENTS.md](AGENTS.md).

Predict with the final model:

```python
from src.inference import InferenceModel
model = InferenceModel.from_folder("outputs/final")
model.predict(df, apply_prior=True)   # df with Ptolemy_Lat, Ptolemy_Lon (+ province)
```
