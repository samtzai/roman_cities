# AGENTS.md — roman_cities

Guide for agents and people working on this repository.

## What it is
Correction of Ptolemy's coordinates of Roman Hispania into modern coordinates (lat/lon) with
affine maps (global or per province), evaluated with leave-one-out (a new city in an area
with known cities). Every experiment is a **DVC pipeline** (`dvc.yaml`) driven by `params.yaml`.

## Environment
- Python 3.12 (`.python-version`), managed with **uv** (`uv sync`; `uv.lock` is versioned).
- `make install` · `make repro` (= `uv run dvc repro`) · `make test` · `make lint` · `make format`.
- Geodata (land mask + DEM, ~50 MB): `dvc repro download_geodata` (cache in `data/geodata`).

## Conventions (COMVIS / The Architect)
- **One source of parameters**: `params.yaml` (starts with `output_path`, `random_seed`).
  Never hard-code a parameter in `src/`; read it with `src.utils.params.load_params()`.
- Every stage runs as `python3 -m src.<module>`, lists the `src/` modules it imports in
  `deps:` and the parameter keys it reads in `params:` (`random_seed` included where used).
- Metrics as JSON (`metrics:` with `cache: false`), plots as CSV (`plots:`).
- Experiment grids use `matrix:` (`cv`) or `foreach:` (`cv_raw`).
- Code: pathlib, type hints, fit/predict classes with `to_dict` / `from_dict`,
  ruff (line length 100, rules N,E,F,I,C,B,UP,PD,NPY). Tests in `tests/` with pytest.
- Commits: Conventional Commits (`feat(cv): ...`, `fix: ...`, `docs: ...`), subject ≤ 72 chars.
- Anything in `calculator/calc.js` must stay numerically identical to `src/calculator.py`
  (`tests/test_calculator.py` runs `node calculator/check.js`, tolerance 0.01 km). Likewise the
  `EmpireCalculator` in `calc.js` must match `src/empire/calculator.py`
  (`tests/test_empire_calculator.py` runs `node calculator/check_empire.js`).
- The Roman Empire extension (`src/empire/`, `empire_*` stages, `empire:` block of `params.yaml`) never
  changes a Hispania module or output; it only reuses their classes by subclassing
  (e.g. `RegionTerrain`). Docs: `docs/EMPIRE.md`.
- Never push or open a merge request without the owner's explicit approval.

## Layout
| Path | Role |
|------|------|
| `src/prepare_data.py`, `src/places.py` | 241-place table (98 curated + 143 new) |
| `src/splits.py` | shared leave-one-out folds |
| `src/model.py` | `LinearMap` (global affine) and `ProvinceLinear` (per province, pooled) |
| `src/oof.py` | inner out-of-fold errors and robust z (radii, suspects list) |
| `src/uncertainty.py` | `CityUncertainty`: per-city 80/90 % radii and confidence level |
| `src/site_prior.py` | land / terrain prior (post-processing) and geodata download |
| `src/run_cv.py` | one experiment cell (radii and prior use the training fold only; stores each fold's map) |
| `src/aggregate.py` | summary, paired per-city Wilcoxon + Holm, reference and best method, error per place type |
| `src/jackknife.py` | mean map and jackknife spread of the leave-one-out maps |
| `src/confidence.py`, `src/suspects.py` | calibration report, per-city confidence, suspects |
| `src/residuals.py` | residual analysis: Moran's I / variogram, shift-only and local IDW correction |
| `src/ellipses.py`, `src/run_ellipses.py`, `src/ellipse_report.py` | conformal ellipses (Mahalanobis score, leave-one-out covariance) next to the circles; stages `ellipses`, `ellipse_report` |
| `src/figures/` | figures (`python3 -m src.figures`) |
| `src/fit_final.py`, `src/inference.py` | final model and `InferenceModel` |
| `src/export_calculator.py`, `src/calculator.py` | stage `export_calculator` and the runtime `Calculator` (numpy/pandas only, ships in the wheel) |
| `calculator/` | static online calculator (Leaflet, `calc.js` = JS twin of `src/calculator.py`); bundle files are DVC outs with `cache: false`, so git versions them |
| `src/empire/` | Roman Empire extension: `prepare`, `projection` (LAEA per region), `model` (`EmpireAffine`), `geo`/`prior` (per-region terrain prior), `splits` (leave-one-site-out), `run_cv`, `aggregate`, `figures`, `calculator`, `export` |
| `calculator/empire/` | empire bundle (DVC outs with `cache: false`): `models.json`, `prior_grids.bin`, `reference_predictions.json` |
| `data/ptolemy_oikoumene_places.csv`, `scripts/build_empire_places.py` | 2,428 places of the whole *Geography* (sources in `data/SOURCES_empire.md`) |
| `notebooks/` | Colab notebook of the calculator |
| `src/paper/` | Hispania paper, 98 curated cities only (`paper:` block, `paper_*` stages, `outputs/paper/`): `core` (`PolyMap`, km residuals), `data`, `splits`, `poly_compare`, `assumptions`, `spatial_autocorr`, `influence`, `ellipses_cov`, `regions`, `zones`, `compare_methods`, `knowledge`, `outliers`, `site_probability` (library), `tables` |
| `src/figures/paper_hispania/` | figures of the Hispania paper (stage `paper_figures`) |

## Rules of the evaluation (do not break them)
- Anything fitted (map, radii, prior) uses **only the training fold**; test places are never
  used for fitting or calibration.
- All cells share the same outer folds (`outputs/splits/splits.json`), so per-city
  comparisons are paired.
- The headline set is **E98** (the 98 curated cities), comparable across training sets.
- The best method is the lowest leave-one-out MAE on E98 (`selection` in `params.yaml`); the
  simple reference (`reference`) is shown next to it. Report the Holm-corrected tests next to
  every comparison, and say that leave-one-out measures a new city among known ones.
