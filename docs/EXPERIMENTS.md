# Running and comparing experiments

There are two entry points; both read the same configuration (`src/config.py`).

| Goal | Command | Output |
|------|---------|--------|
| **Compare** models / datasets / settings quickly (no plots, no network) | `python -m src.experiments` | 3 CSV files in `outs/experiments/` |
| Full **report** for one dataset (plots, maps, PDF) | `python -m src.cli -i data/<file>.xlsx -o outs/<name> --use-folds` | PDF + PNG + XLSX in `outs/<name>/` |
| Full reports for the default datasets | `python run_analysis.py` (k-fold + confident learning) | `outs/<dataset>_kfold/` |

## `python -m src.experiments`

```bash
python -m src.experiments --list                                   # datasets and model aliases
python -m src.experiments                                          # muller98 + fused_mean98, all models
python -m src.experiments -d madrid98 muller98 -m polynomial1 rf xgboost
python -m src.experiments --repeats 5 --split spatial              # blocked (spatial) CV
python -m src.experiments --repeats 5 --confident-learning         # filter outliers in train folds
python -m src.experiments -m polynomial1 --repeats 5 --post coast prior   # geographic post-processing
python -m src.experiments -d madrid98 greacus98 muller98 -m polynomial1   # + persistent-outlier report
python -m src.experiments -d hispania_expanded --eval-original98 -m polynomial1  # train on 241, score the 98
```

* **Datasets**: names from `DATASETS` in `src/config.py`, or paths to Excel files with the
  columns `City, Ptolemy_Lat, Ptolemy_Lon, Modern_Lat, Modern_Lon`. City names are normalised
  on load (whitespace, `ACCINIPO` -> `ACINIPPO`). Default: `muller98` (best single edition in
  held-out tests) and `fused_mean98`, a virtual dataset with the per-city mean of the Madrid,
  Graecus and Müller Ptolemaic coordinates (built by `src/editions.py`).
* **Models**: aliases from `MODEL_ALIASES` (`polynomial1..3`, `spline`, `rf`, `xgboost`,
  `neural_net`). The raw Ptolemaic coordinates (`Original`) and the linear baseline
  (`1st Degree Polynomial`) are always included.
* **Cross-validation**: `--folds` (default 5) x `--repeats` (default 1). Every city is a
  held-out city exactly once per repeat; all metrics are computed on held-out cities only.
  * `--split random`: shuffled k-fold.
  * `--split spatial`: cities are grouped in geographic blocks (k-means on the modern
    coordinates) and whole blocks are held out, which is a harsher and more honest estimate when
    neighbouring cities share the same local distortion.
* **Expanded dataset** (`hispania_expanded`, `hispania_expanded_certain`,
  `hispania_expanded_xi`): the 98 cities plus other identified places of Ptolemy 2.4-2.6
  (cities, river mouths, capes), see [data/SOURCES_expanded.md](../data/SOURCES_expanded.md).
  `--eval-original98` keeps the folds of the whole dataset but scores only the original 98
  cities, so the numbers are directly comparable with `muller98`.
* **Confident learning** (`--confident-learning`) only filters the *training* folds; the
  held-out fold is never filtered, so numbers stay comparable with and without it.

* **Post-processing** (`--post none coast prior`, `none` is always run as reference):
  * `coast`: predictions in the sea are moved 5 km inside the nearest coastline.
  * `prior`: land / terrain prior (`src/site_prior.py`). Each prediction becomes the posterior
    mean over candidate sites within 75 km of a Gaussian error model (scale from the training
    residuals), restricted to land and weighted by `(p_city / p_land)^lambda` of (elevation,
    slope); `p_city` is estimated on the training cities only. `--prior-lambda` (default 0.5).
  * Both need the cached land mask and DEM (Natural Earth 10m land + AWS Terrarium tiles,
    ~57 MB, git-ignored): `python -m src.site_prior download` (`status` to check). Without
    the cache the runner stops with a clear error; nothing is downloaded implicitly.

### Outputs (`--output`, default `outs/experiments/`)

* `summary.csv` - one row per (dataset, model, post):
  * `mae_km`, `median_km`, `p90_km`: haversine errors of the pooled out-of-fold predictions of
    each repeat, averaged over repeats (`mae_km_std` = std over repeats);
  * `r80_km` / `cov80`, `r90_km` / `cov90`: split-conformal radii for 80 / 90 % coverage
    (calibrated on the other folds of the same repeat) and their empirical coverage;
  * `wilcoxon_p`: paired Wilcoxon signed-rank test of per-city errors vs the linear baseline
    without post-processing on the same dataset;
  * RMSE / max error in km, MAE in degrees and R2 for lat/lon (fold means).
* `results_folds.csv` - per-fold metrics for every (dataset, model, post, repeat, fold).
* `predictions.csv` - every held-out prediction (city, true and predicted coordinates, error in km).
* `outliers.csv` - written when two or more of `madrid98`, `greacus98`, `muller98` are run:
  per-city error in each edition (linear baseline) with `category` = `all editions` (error
  above the 90 % radius everywhere: wrong identification or an error in Ptolemy's source) or
  `single edition: <name>` (likely a copying error in that edition).

## Expanded dataset: first results

5 x 5-fold CV, linear baseline unless stated, MAE in km on held-out places
(`/eval98`: trained on the expanded folds, scored on the original 98 cities only).

| Training data (rows) | scored on | random | random + prior | spatial | spatial + prior |
|---|---|---|---|---|---|
| `muller98` (98) | 98 | 69.1 | 66.7 | 70.8 | 68.9 |
| `hispania_expanded` (241) | 98 originals | **67.2** | **65.1** | **69.3** | **67.6** |
| `hispania_expanded_certain` (177) | 98 originals | 67.7 | 65.5 | 71.6 | 69.9 |
| `hispania_expanded_xi` (241) | 98 originals (Xi coords) | 69.7 | - | 72.2 | - |
| `hispania_expanded` (241) | all 241 | 72.3 | 70.9 | 75.4 | 74.2 |
| `hispania_expanded_certain` (177) | all 177 | 71.9 | 70.9 | 77.3 | 76.3 |

* Training on the expanded set improves the original 98 by ~2 km (random, Wilcoxon p < 0.001;
  spatial p = 0.03) and adds up with the site prior.
* Flexible models: with 241 places the cubic polynomial beats linear under random CV
  (65.5 vs 72.3 km on all places, 62.9 vs 67.2 on the originals) but not under spatial CV
  (84.4 vs 75.4), so the extra flexibility interpolates, it does not extrapolate.
* New places are harder than the curated 98 (linear, random: new `certain` cities 78 km vs 67).

## Edition disagreements

`python -m src.editions [-o report.csv]` lists the cities whose Ptolemaic coordinates differ
between the three editions and flags the edition that disagrees with the other two by more
than 20' (`suspect_edition`).

### Adding a model or a dataset

* Dataset: add one line to `DATASETS` in `src/config.py` (`EXPERIMENT_DATASETS` sets the
  runner defaults).
* Model: add its `ModelConfig` in `AnalysisConfig.__post_init__`, a branch in
  `ModelFactory.create_model` and an alias in `MODEL_ALIASES`. It is then available in both entry points.

## Tests

```bash
make test        # or: python -m pytest
```
