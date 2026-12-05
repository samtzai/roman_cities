"""
Stage ``cv``: one experiment cell = (training data, model) under one CV strategy.

For every leave-one-out fold of ``splits.json``:

1. training places = the training fold (``d0_98``: only its original 98 cities);
2. fit the model; an inner K-fold on the training places gives out-of-fold errors (km);
3. per-city uncertainty (``src/uncertainty.py``) calibrated on those inner errors;
4. predict the held-out places, with and without the land/terrain prior
   (``src/site_prior.py``, calibrated on the training places).

The held-out places never take part in steps 2-4. Outputs (in ``--output-dir``):

* ``predictions.csv`` - one row per held-out place x repeat x post-processing, with the
  prediction, error, 80/90 % radii, coverage flags, confidence level and PIT value;
* ``maps.json``       - the map fitted in every fold (``to_dict``); for leave-one-out these are the
  jackknife replicates (``in_pool``: the held-out place belongs to the training pool, so the map
  differs from the full fit): their mean is the final map and their spread its uncertainty;
* ``metrics.json``    - MAE / median / p90 / R² / coverage per post-processing and evaluation
  set (E98 = the original 98 cities, Enew = the new places, Eall = all).

    python3 -m src.run_cv --split loo --train-data d1_241 --model linear \\
        --output-dir outputs/cv/loo/d1_241/linear
    python3 -m src.run_cv --raw --split loo --output-dir outputs/cv/loo/raw
    python3 -m src.run_cv --split spatial --splits outputs/splits/spatial.json \\
        --train-data d0_98 --model linear --output-dir outputs/cv_spatial/d0_98/linear
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.metrics import EVAL_SETS, eval_mask, haversine_km, repeat_metrics
from src.model import build_model
from src.oof import oof_errors
from src.splits import SPLITS, load_folds
from src.uncertainty import CityUncertainty
from src.utils.io import write_json
from src.utils.params import load_params

META = ["City", "is_original98", "province", "source_group", "confidence"]


@dataclass
class Cell:
    """Everything a fold needs (shared with the worker processes by fork)."""

    places: pd.DataFrame
    subset: str
    model_spec: dict[str, Any] | None
    uncertainty: dict[str, Any]
    inner_folds: int
    seed: int
    posts: tuple[str, ...]
    prior: Any = None


_CELL: Cell | None = None


def _base_rows(test: pd.DataFrame, pred: np.ndarray, repeat: int, fold: int) -> pd.DataFrame:
    rows = test[META].reset_index(drop=True).rename(columns={"confidence": "identification"})
    rows.insert(0, "fold", fold)
    rows.insert(0, "repeat", repeat)
    rows["true_lat"] = test.Modern_Lat.to_numpy()
    rows["true_lon"] = test.Modern_Lon.to_numpy()
    rows["pred_lat"], rows["pred_lon"] = pred[:, 0], pred[:, 1]
    rows["err_km"] = haversine_km(rows.true_lat, rows.true_lon, rows.pred_lat, rows.pred_lon)
    return rows


def run_fold(job: tuple[int, int, np.ndarray, np.ndarray]) -> tuple[pd.DataFrame, dict]:
    """Fit and predict one (repeat, fold); returns (predictions, fitted map)."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):  # one BLAS thread per worker process
        return _run_fold(job)


def _run_fold(job: tuple[int, int, np.ndarray, np.ndarray]) -> tuple[pd.DataFrame, dict]:
    repeat, fold, train_idx, test_idx = job
    cell = _CELL
    df = cell.places
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    if cell.model_spec is None:  # raw Ptolemy coordinates, no model
        rows = _base_rows(test, test[["Ptolemy_Lat", "Ptolemy_Lon"]].to_numpy(float), repeat, fold)
        rows["post"] = "none"
        return rows, {}
    # held-out places that are outside the training pool give a map identical to the full fit
    in_pool = cell.subset == "all" or bool(test.is_original98.astype(bool).all())
    if cell.subset == "original":
        train = train[train.is_original98.astype(bool)]
    seed = cell.seed + 1000 * repeat + fold

    def make():
        return build_model(cell.model_spec)

    oof = oof_errors(train, make, cell.inner_folds, seed)
    model = make().fit(train)
    p_test, p_train = model.predict(test), model.predict(train)
    unc = CityUncertainty(**cell.uncertainty).fit(train, oof)
    radii = unc.predict(test).reset_index(drop=True)

    out = []
    for post in cell.posts:
        pred = p_test
        if post == "prior":
            cell.prior.fit(train.Modern_Lat, train.Modern_Lon, p_train[:, 0], p_train[:, 1])
            lat, lon = cell.prior.apply(p_test[:, 0], p_test[:, 1])
            pred = np.column_stack([lat, lon])
        rows = _base_rows(test, pred, repeat, fold)
        rows["post"] = post
        rows = pd.concat([rows, radii], axis=1)
        rows["inside_80"] = rows.err_km <= rows.radius_80
        rows["inside_90"] = rows.err_km <= rows.radius_90
        rows["inside_90_global"] = rows.err_km <= rows.radius_90_global
        rows["pit"] = unc.pit(test, rows.err_km.to_numpy())
        rows["n_train"] = len(train)
        out.append(rows)
    record = {
        "repeat": repeat,
        "fold": fold,
        "test": test.City.tolist(),
        "in_pool": in_pool,
        "model": model.to_dict(),
    }
    return pd.concat(out, ignore_index=True), record


def summarise(pred: pd.DataFrame) -> dict[str, Any]:
    """``metrics.json`` content: per post-processing and evaluation set."""
    out: dict[str, Any] = {}
    for post, g in pred.groupby("post", sort=False):
        out[post] = {}
        for es in EVAL_SETS:
            sub = g[eval_mask(g, es)]
            if len(sub):
                out[post][es] = repeat_metrics(sub)
    return out


def run_cell(cell: Cell, folds: list, workers: int = 1) -> tuple[pd.DataFrame, list[dict]]:
    """Run all folds of a cell (in parallel worker processes when ``workers > 1``)."""
    global _CELL
    _CELL = cell
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
            results = list(ex.map(run_fold, folds))
    else:
        results = [run_fold(f) for f in folds]
    preds = pd.concat([r[0] for r in results], ignore_index=True)
    return preds, [r[1] for r in results if r[1]]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--splits", default="outputs/splits/splits.json")
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--train-data", default="d0_98")
    parser.add_argument("--model", default="linear")
    parser.add_argument("--raw", action="store_true", help="score Ptolemy's raw coordinates")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    params = load_params()
    places = pd.read_csv(args.data)
    folds = load_folds(args.splits, args.split)
    if args.raw:
        cell = Cell(places, "all", None, {}, 0, params["random_seed"], ("none",))
        key = {"split": args.split, "data": "raw", "model": "raw"}
    else:
        variant = params["data_variants"][args.train_data]
        posts = tuple(params["post"]["variants"])
        prior = None
        if "prior" in posts:
            from src.site_prior import SitePrior, load_geo

            pp = params["post"]["prior"]
            geo = load_geo(params["geodata"]["cache_dir"])
            prior = SitePrior(geo, lam=pp["lam"], radius_km=pp["radius_km"], step_km=pp["step_km"])
        cell = Cell(
            places=places,
            subset=variant["subset"],
            model_spec=params["models"][args.model],
            uncertainty=params["uncertainty"],
            inner_folds=params["cv"]["inner_folds"],
            seed=params["random_seed"],
            posts=posts,
            prior=prior,
        )
        key = {
            "split": args.split,
            "data": args.train_data,
            "model": args.model,
        }
    preds, maps = run_cell(cell, folds, params["computing"]["cpu_workers"])
    for k, v in reversed(key.items()):
        preds.insert(0, k, v)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)
    write_json(maps, out / "maps.json")
    metrics = {"cell": key, "post": summarise(preds)}
    write_json(metrics, out / "metrics.json")
    m = metrics["post"]["none"]["E98"]
    print(f"{key}: E98 MAE {m['mae_km']:.1f} km, median {m['median_km']:.1f}, R² {m['r2_km']:.3f}")


if __name__ == "__main__":
    main()
