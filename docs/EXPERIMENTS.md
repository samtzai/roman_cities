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
