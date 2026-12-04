"""
Stage ``cv``: one experiment cell = (training data, model, cleaning) under one CV strategy.

For every (repeat, fold) of ``splits.json``:

1. training places = the training fold (``d0_98``: only its original 98 cities);
2. inner K-fold on the training places -> out-of-fold errors (km);
3. cleaning (``src/cleaning.py``) -> per-place weights; fit the model with them;
4. per-city uncertainty (``src/uncertainty.py``) calibrated on the same inner errors;
5. predict the held-out places, with and without the land/terrain prior
   (``src/site_prior.py``, calibrated on the kept training places).

The held-out places never take part in steps 2-4. Outputs (in ``--output-dir``):

* ``predictions.csv`` - one row per held-out place x repeat x post-processing, with the
  prediction, error, 80/90 % radii, coverage flags, confidence level and PIT value;
* ``cleaning_log.csv`` - training places flagged by the cleaner in each fold;
* ``metrics.json``    - MAE / median / p90 / R² / coverage per post-processing and evaluation
  set (E98 = the original 98 cities, Enew = the new places, Eall = all).

    python3 -m src.run_cv --split spatial --train-data d1_241 --model linear --cleaning none \\
        --output-dir outputs/cv/spatial/d1_241/linear/none
    python3 -m src.run_cv --raw --split random --output-dir outputs/cv/random/raw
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

from src.cleaning import build_cleaner, oof_errors
from src.metrics import EVAL_SETS, eval_mask, haversine_km, repeat_metrics
from src.model import build_model
from src.splits import load_folds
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
    cleaning_spec: dict[str, Any]
    uncertainty: dict[str, Any]
    inner_folds: int
    seed: int
    posts: tuple[str, ...]
    prior: Any = None


_CELL: Cell | None = None


def select_inputs(places: pd.DataFrame, edition: str) -> pd.DataFrame:
    """Use the default (Müller + Xi) or the all-Xi Ptolemaic coordinates as model inputs."""
    df = places.copy()
    if edition == "xi":
        df["Ptolemy_Lat"], df["Ptolemy_Lon"] = df.Ptolemy_Lat_Xi, df.Ptolemy_Lon_Xi
    elif edition != "default":
        raise ValueError(f"Unknown edition {edition!r}")
    return df


def _base_rows(test: pd.DataFrame, pred: np.ndarray, repeat: int, fold: int) -> pd.DataFrame:
    rows = test[META].reset_index(drop=True).rename(columns={"confidence": "identification"})
    rows.insert(0, "fold", fold)
    rows.insert(0, "repeat", repeat)
    rows["true_lat"] = test.Modern_Lat.to_numpy()
    rows["true_lon"] = test.Modern_Lon.to_numpy()
    rows["pred_lat"], rows["pred_lon"] = pred[:, 0], pred[:, 1]
    rows["err_km"] = haversine_km(rows.true_lat, rows.true_lon, rows.pred_lat, rows.pred_lon)
    return rows


def run_fold(job: tuple[int, int, np.ndarray, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit and predict one (repeat, fold); returns (predictions, cleaning log)."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):  # one BLAS thread per worker process
        return _run_fold(job)


def _run_fold(job: tuple[int, int, np.ndarray, np.ndarray]) -> tuple[pd.DataFrame, pd.DataFrame]:
    repeat, fold, train_idx, test_idx = job
    cell = _CELL
    df = cell.places
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    if cell.model_spec is None:  # raw Ptolemy coordinates, no model
        rows = _base_rows(test, test[["Ptolemy_Lat", "Ptolemy_Lon"]].to_numpy(float), repeat, fold)
        rows["post"] = "none"
        return rows, pd.DataFrame()
    if cell.subset == "original":
        train = train[train.is_original98.astype(bool)]
    seed = cell.seed + 1000 * repeat + fold

    def make():
        return build_model(cell.model_spec)

    oof = oof_errors(train, make, cell.inner_folds, seed)
    res = build_cleaner(cell.cleaning_spec, seed).fit_apply(train, oof)
    model = make().fit(train, sample_weight=res.weights)
    p_test, p_train = model.predict(test), model.predict(train)
    unc = CityUncertainty(**cell.uncertainty).fit(train, oof)
    radii = unc.predict(test).reset_index(drop=True)

    out = []
    for post in cell.posts:
        pred = p_test
        if post == "prior":
            keep = res.weights > 0
            t = train[keep]
            cell.prior.fit(t.Modern_Lat, t.Modern_Lon, p_train[keep, 0], p_train[keep, 1])
            lat, lon = cell.prior.apply(p_test[:, 0], p_test[:, 1])
            pred = np.column_stack([lat, lon])
        rows = _base_rows(test, pred, repeat, fold)
        rows["post"] = post
        rows = pd.concat([rows, radii], axis=1)
        rows["inside_80"] = rows.err_km <= rows.radius_80
        rows["inside_90"] = rows.err_km <= rows.radius_90
        rows["inside_90_global"] = rows.err_km <= rows.radius_90_global
        rows["pit"] = unc.pit(test, rows.err_km.to_numpy())
        rows["n_train"] = int((res.weights > 0).sum())
        rows["n_removed"] = res.n_flagged
        out.append(rows)
    log = train.loc[res.flagged, ["City", "is_original98", "province"]].copy()
    log["oof_km"], log["score"] = oof[res.flagged], res.score[res.flagged]
    log["weight"] = res.weights[res.flagged]
    log.insert(0, "fold", fold)
    log.insert(0, "repeat", repeat)
    return pd.concat(out, ignore_index=True), log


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


def run_cell(cell: Cell, folds: list, workers: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all folds of a cell (in parallel worker processes when ``workers > 1``)."""
    global _CELL
    _CELL = cell
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
            results = list(ex.map(run_fold, folds))
    else:
        results = [run_fold(f) for f in folds]
    preds = pd.concat([r[0] for r in results], ignore_index=True)
    logs = [r[1] for r in results if len(r[1])]
    return preds, (pd.concat(logs, ignore_index=True) if logs else pd.DataFrame())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--splits", default="outputs/splits/splits.json")
    parser.add_argument("--split", required=True, choices=["random", "spatial"])
    parser.add_argument("--train-data", default="d0_98")
    parser.add_argument("--model", default="linear")
    parser.add_argument("--cleaning", default="none")
    parser.add_argument("--raw", action="store_true", help="score Ptolemy's raw coordinates")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    params = load_params()
    places = pd.read_csv(args.data)
    folds = load_folds(args.splits, args.split)
    if args.raw:
        cell = Cell(places, "all", None, {}, {}, 0, params["random_seed"], ("none",))
        key = {"split": args.split, "data": "raw", "model": "raw", "cleaning": "none"}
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
            places=select_inputs(places, variant.get("edition", "default")),
            subset=variant["subset"],
            model_spec=params["models"][args.model],
            cleaning_spec=params["cleaning"][args.cleaning],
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
            "cleaning": args.cleaning,
        }
    preds, log = run_cell(cell, folds, params["computing"]["cpu_workers"])
    for k, v in reversed(key.items()):
        preds.insert(0, k, v)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)
    log.to_csv(out / "cleaning_log.csv", index=False)
    metrics = {"cell": key, "post": summarise(preds)}
    if len(log):
        metrics["flagged_per_fold"] = float(len(log) / len(folds))
    write_json(metrics, out / "metrics.json")
    m = metrics["post"]["none"]["E98"]
    print(f"{key}: E98 MAE {m['mae_km']:.1f} km, median {m['median_km']:.1f}, R² {m['r2_km']:.3f}")


if __name__ == "__main__":
    main()
