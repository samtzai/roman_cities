"""
Stage ``empire_cv``: one experiment cell (model) under leave-one-site-out.

For every fold of ``splits.json``:

1. fit the model on the training places; an inner K-fold on them gives out-of-fold errors (km);
2. per-place conformal radii (``src/uncertainty.py``) calibrated on those inner errors;
3. predict the held-out places, without and with the regional terrain prior
   (``src/empire/prior.py``, calibrated on the training places of the region).

The held-out places never take part in steps 1-3. Outputs (in ``--output-dir``):

* ``predictions.csv`` - one row per held-out place x post-processing: prediction, error, 80/90 %
  radii, coverage flags, confidence level and PIT value;
* ``maps.json``       - the map fitted in every fold (jackknife replicates, ``to_dict`` without
  the region centres): their mean is the final map and their spread its uncertainty;
* ``metrics.json``    - overall metrics per post-processing.

    python3 -m src.empire.run_cv --model province_pooled \\
        --output-dir outputs/empire/cv/province_pooled
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.empire.metrics import error_summary
from src.empire.model import build_model
from src.empire.projection import region_centres
from src.metrics import haversine_km
from src.oof import oof_errors
from src.splits import load_folds
from src.uncertainty import CityUncertainty
from src.utils.io import write_json
from src.utils.params import load_params

META = ["City", "site_id", "region_id", "region", "province", "place_type", "confidence"]


@dataclass
class Cell:
    """Everything a fold needs (shared with the worker processes by fork)."""

    places: pd.DataFrame
    centres: dict[str, tuple[float, float]]
    model_spec: dict[str, Any]
    uncertainty: dict[str, Any]
    inner_folds: int
    seed: int
    posts: tuple[str, ...]
    prior: Any = None


_CELL: Cell | None = None


def _rows(test: pd.DataFrame, pred: np.ndarray, fold: int) -> pd.DataFrame:
    rows = test[META].reset_index(drop=True).rename(columns={"confidence": "identification"})
    rows.insert(0, "fold", fold)
    rows["true_lat"], rows["true_lon"] = test.Modern_Lat.to_numpy(), test.Modern_Lon.to_numpy()
    rows["pred_lat"], rows["pred_lon"] = pred[:, 0], pred[:, 1]
    rows["err_km"] = haversine_km(rows.true_lat, rows.true_lon, rows.pred_lat, rows.pred_lon)
    return rows


def run_fold(job: tuple) -> tuple[pd.DataFrame, dict]:
    """Fit and predict one fold; returns (predictions, fitted map)."""
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):  # one BLAS thread per worker process
        return _run_fold(job)


def _run_fold(job: tuple) -> tuple[pd.DataFrame, dict]:
    _, fold, train_idx, test_idx = job
    cell = _CELL
    train, test = cell.places.iloc[train_idx], cell.places.iloc[test_idx]
    seed = cell.seed + fold

    def make():
        return build_model(cell.model_spec, cell.centres)

    oof = oof_errors(train, make, cell.inner_folds, seed)
    model = make().fit(train)
    p_test, p_train = model.predict(test), model.predict(train)
    radii = CityUncertainty(**cell.uncertainty).fit(train, oof)
    unc = radii.predict(test).reset_index(drop=True)
    out = []
    for post in cell.posts:
        pred = p_test
        if post == "prior":
            pred = cell.prior.apply(train, p_train, test, p_test)
        rows = _rows(test, pred, fold)
        rows.insert(1, "post", post)
        rows = pd.concat([rows, unc], axis=1)
        rows["inside_80"] = rows.err_km <= rows.radius_80
        rows["inside_90"] = rows.err_km <= rows.radius_90
        rows["inside_90_global"] = rows.err_km <= rows.radius_90_global
        rows["pit"] = radii.pit(test, rows.err_km.to_numpy())
        rows["n_train"] = len(train)
        out.append(rows)
    record = model.to_dict()
    record.pop("centres")
    return pd.concat(out, ignore_index=True), {"fold": fold, "test": test.City.tolist(), **record}


def run_cell(cell: Cell, folds: list, workers: int = 1) -> tuple[pd.DataFrame, list[dict]]:
    """Run all folds of a cell (in parallel worker processes when ``workers > 1``)."""
    global _CELL
    _CELL = cell
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
            results = list(ex.map(run_fold, folds, chunksize=16))
    else:
        results = [run_fold(f) for f in folds]
    return pd.concat([r[0] for r in results], ignore_index=True), [r[1] for r in results]


def summarise(pred: pd.DataFrame, regions: pd.DataFrame) -> dict[str, Any]:
    """``metrics.json`` content: overall metrics per post-processing."""
    return {post: error_summary(g, regions) for post, g in pred.groupby("post", sort=False)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/empire/data/places.csv")
    parser.add_argument("--regions", default="outputs/empire/data/regions.csv")
    parser.add_argument("--splits", default="outputs/empire/splits/splits.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    params = load_params()
    cfg = params["empire"]
    places, regions = pd.read_csv(args.data), pd.read_csv(args.regions)
    posts = tuple(cfg["post"]["variants"])
    prior = None
    if "prior" in posts:
        from src.empire.geo import EmpireGeo
        from src.empire.prior import EmpirePrior

        pp = dict(cfg["post"]["prior"])
        geo = EmpireGeo(cfg["geodata"]["cache_dir"], cfg["geodata"]["zoom"])
        prior = EmpirePrior(geo, regions, pp.pop("min_places"), **pp)
        prior.warm()  # build every region before forking the workers
    cell = Cell(
        places=places,
        centres=region_centres(places),
        model_spec=cfg["models"][args.model],
        uncertainty={k: v for k, v in cfg["uncertainty"].items() if k != "inner_folds"},
        inner_folds=cfg["uncertainty"]["inner_folds"],
        seed=params["random_seed"],
        posts=posts,
        prior=prior,
    )
    preds, maps = run_cell(cell, load_folds(args.splits), params["computing"]["cpu_workers"])
    preds.insert(0, "model", args.model)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds.to_csv(out / "predictions.csv", index=False)
    (out / "maps.json").write_text(json.dumps(maps, separators=(",", ":")))
    metrics = {"cell": {"model": args.model}, "post": summarise(preds, regions)}
    write_json(metrics, out / "metrics.json")
    m = metrics["post"]["none"]
    print(
        f"{args.model}: MAE {m['mae_km']:.1f} km, median {m['median_km']:.1f}, R² {m['r2_km']:.3f}"
    )


if __name__ == "__main__":
    main()
