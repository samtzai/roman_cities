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
python -m src.experiments                                          # default datasets, all models
python -m src.experiments -d madrid98 muller98 -m polynomial1 rf xgboost
python -m src.experiments --repeats 5 --split spatial              # blocked (spatial) CV
python -m src.experiments --repeats 5 --confident-learning         # filter outliers in train folds
```

* **Datasets**: names from `DATASETS` in `src/config.py`, or paths to Excel files with the
  columns `City, Ptolemy_Lat, Ptolemy_Lon, Modern_Lat, Modern_Lon`.
* **Models**: aliases from `MODEL_ALIASES` (`polynomial1..3`, `spline`, `rf`, `xgboost`,
  `neural_net`). The raw Ptolemaic coordinates (`Original`) are always included as baseline.
* **Cross-validation**: `--folds` (default 5) x `--repeats` (default 1). Every city is a
  held-out city exactly once per repeat; all metrics are computed on held-out cities only.
  * `--split random`: shuffled k-fold.
  * `--split spatial`: cities are grouped in geographic blocks (k-means on the modern
    coordinates) and whole blocks are held out, which is a harsher and more honest estimate when
    neighbouring cities share the same local distortion.
* **Confident learning** (`--confident-learning`) only filters the *training* folds; the
  held-out fold is never filtered, so numbers stay comparable with and without it.

### Outputs (`--output`, default `outs/experiments/`)

* `summary.csv` - one row per (dataset, model): mean MAE / median / RMSE / max error in **km**
  (haversine), MAE in degrees and R2 for lat/lon, over all folds and repeats.
* `results_folds.csv` - the same metrics for every (dataset, model, repeat, fold).
* `predictions.csv` - every held-out prediction (city, true and predicted coordinates, error in km).
  Join it with external layers (elevation, distance to coast, river/road network, ...) to study
  where the models fail.

### Adding a model or a dataset

* Dataset: add one line to `DATASETS` in `src/config.py`.
* Model: add its `ModelConfig` in `AnalysisConfig.__post_init__`, a branch in
  `ModelFactory.create_model` and an alias in `MODEL_ALIASES`. It is then available in both entry points.

## Tests

```bash
make test        # or: python -m pytest
```
