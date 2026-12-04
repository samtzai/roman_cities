# AGENTS.md — roman_cities

Guide for agents and people working on this repository.

## What it is
Correction of Ptolemy's coordinates of Roman Hispania into modern coordinates (lat/lon) with
affine maps (global or per province), evaluated with repeated random and spatial
cross-validation. Every experiment is a **DVC pipeline** (`dvc.yaml`) driven by `params.yaml`.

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
- Experiment grids use `matrix:` (`cv`, `cv_ablation_*`) or `foreach:` (`cv_raw`).
- Code: pathlib, type hints, fit/predict classes with `to_dict` / `from_dict`,
  ruff (line length 100, rules N,E,F,I,C,B,UP,PD,NPY). Tests in `tests/` with pytest.
- Commits: Conventional Commits (`feat(cv): ...`, `fix: ...`, `docs: ...`), subject ≤ 72 chars.
- Never push or open a merge request without the owner's explicit approval.

## Layout
| Path | Role |
|------|------|
| `src/prepare_data.py`, `src/places.py` | 241-place table (98 curated + 143 new) |
| `src/splits.py` | shared repeated random / spatial (k-means blocks) folds |
| `src/model.py` | `LinearMap` (global affine) and `ProvinceLinear` (per province, pooled) |
| `src/cleaning.py` | confident learning: robust z of inner OOF errors (drop / Huber), cleanlab |
| `src/uncertainty.py` | `CityUncertainty`: per-city 80/90 % radii and confidence level |
| `src/site_prior.py` | land / terrain prior (post-processing) and geodata download |
| `src/run_cv.py` | one experiment cell (nested: cleaning and radii use the training fold only) |
| `src/aggregate.py` | summary, paired per-city Wilcoxon + Holm, best method |
| `src/confidence.py`, `src/suspects.py` | calibration report, per-city confidence, suspects |
| `src/figures/` | figures (`python3 -m src.figures`) |
| `src/fit_final.py`, `src/inference.py` | final model and `InferenceModel` |

## Rules of the evaluation (do not break them)
- Anything fitted (cleaning, radii, prior) uses **only the training fold**; test places are
  never cleaned or used for calibration.
- All cells share the same outer folds (`outputs/splits/splits.json`), so per-city
  comparisons are paired.
- The headline set is **E98** (the 98 curated cities), comparable across training sets.
- The best method is chosen automatically (`selection` in `params.yaml`), never by hand.
