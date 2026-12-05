"""
Stage ``ellipses``: conformal ellipses next to the circles, one experiment cell per call.

Same folds, training sets, models, inner K-fold and difficulty scale as ``src.run_cv``. For every
leave-one-out fold:

1. the inner out-of-fold *residual vectors* (east, north, km) of the training places;
2. an ``EllipseUncertainty`` per variant (``global`` / ``province`` / ``local``) and per scale
   setting (``adaptive`` = the circles' difficulty scale, plain = 1), calibrated on them with a
   leave-one-out covariance (``src/ellipses.py``);
3. the held-out place's covariance matrix, its Mahalanobis distance and the thresholds.

The held-out predictions are read from the ``cv`` stage (``predictions.csv``), so the terrain
prior is included without being refitted; the radii scale is recomputed and checked against it.
``predictions.csv`` of this stage has one row per held-out place x post x variant x adaptive.

    python3 -m src.run_ellipses --train-data d1_241 --model linear \\
        --output-dir outputs/ellipses/d1_241/linear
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
from sklearn.model_selection import KFold

from src.ellipses import EllipseUncertainty, plane_km, residual_km
from src.metrics import haversine_km
from src.model import build_model
from src.splits import load_folds
from src.uncertainty import CityUncertainty, difficulty_features
from src.utils.params import load_params


@dataclass
class Cell:
    places: pd.DataFrame
    subset: str
    model_spec: dict[str, Any]
    uncertainty: dict[str, Any]
    ellipses: dict[str, Any]
    inner_folds: int
    seed: int
    stored: pd.DataFrame  # predictions of the ``cv`` stage of this cell


_CELL: Cell | None = None


def oof_predictions(df: pd.DataFrame, make_model, n_folds: int, seed: int) -> np.ndarray:
    """Inner out-of-fold (lat, lon) predictions: the K-fold of ``src.oof.oof_errors``."""
    pred = np.zeros((len(df), 2))
    for tr, te in KFold(min(n_folds, len(df)), shuffle=True, random_state=seed).split(df):
        pred[te] = make_model().fit(df.iloc[tr]).predict(df.iloc[te])
    return pred


def train_scale(unc: CityUncertainty, train: pd.DataFrame, err: np.ndarray) -> np.ndarray:
    """Difficulty scale of the training places, as ``CityUncertainty.fit`` computes it."""
    f = difficulty_features(train, train, unc.k, True, err)[:, unc._cols]
    return unc._scale_from_features(f)


def _fold(job: tuple[int, int, np.ndarray, np.ndarray]) -> list[dict]:
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        return _run_fold(job)


def _run_fold(job: tuple[int, int, np.ndarray, np.ndarray]) -> list[dict]:
    repeat, fold, train_idx, test_idx = job
    cell = _CELL
    df = cell.places
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    if cell.subset == "original":
        train = train[train.is_original98.astype(bool)]
    seed = cell.seed + 1000 * repeat + fold

    def make():
        return build_model(cell.model_spec)

    oof = oof_predictions(train, make, cell.inner_folds, seed)
    resid = residual_km(train.Modern_Lat, train.Modern_Lon, oof[:, 0], oof[:, 1])
    err = haversine_km(train.Modern_Lat, train.Modern_Lon, oof[:, 0], oof[:, 1])
    unc = CityUncertainty(**cell.uncertainty).fit(train, err)  # as in src.run_cv
    s_train, s_test = train_scale(unc, train, err), float(unc.scale(test)[0])
    pos_train = plane_km(train.Modern_Lat, train.Modern_Lon)
    prov_train = train.province.fillna("Unknown").to_numpy()
    prov_test = test.province.fillna("Unknown").to_numpy()
    stored = cell.stored[(cell.stored.fold == fold) & (cell.stored.repeat == repeat)]

    rows = []
    for variant in cell.ellipses["variants"]:
        for adaptive in cell.ellipses["adaptive"]:
            eu = EllipseUncertainty(
                variant,
                cell.uncertainty["levels"],
                adaptive,
                cell.ellipses["kappa"],
                cell.ellipses["k_local"],
            ).fit(pos_train, prov_train, resid, s_train)
            for st in stored.itertuples():
                lat, lon = float(st.pred_lat), float(st.pred_lon)
                r_test = residual_km(test.Modern_Lat, test.Modern_Lon, [lat], [lon])
                sig = eu.sigma(plane_km([lat], [lon]), prov_test)
                row = {
                    "repeat": repeat,
                    "fold": fold,
                    "City": test.City.iloc[0],
                    "post": st.post,
                    "variant": variant,
                    "adaptive": bool(adaptive),
                    "scale": s_test,
                    "scale_check": float(st.scale),
                    "east_km": float(r_test[0, 0]),
                    "north_km": float(r_test[0, 1]),
                    "sxx": float(sig[0, 0]),
                    "sxy": float(sig[0, 1]),
                    "syy": float(sig[0, 2]),
                    "d_km": float(eu.score(r_test, sig)[0]),  # unscaled Mahalanobis distance
                }
                for lv in eu.levels:
                    row[f"q_{int(round(100 * lv))}"] = eu.q_[lv]
                rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--splits", default="outputs/splits/splits.json")
    parser.add_argument("--cv-dir", default="outputs/cv")
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)

    global _CELL
    params = load_params()
    places = pd.read_csv(args.data)
    stored = pd.read_csv(
        Path(args.cv_dir) / "loo" / args.train_data / args.model / "predictions.csv"
    )
    _CELL = Cell(
        places=places,
        subset=params["data_variants"][args.train_data]["subset"],
        model_spec=params["models"][args.model],
        uncertainty=params["uncertainty"],
        ellipses=params["ellipses"],
        inner_folds=params["cv"]["inner_folds"],
        seed=params["random_seed"],
        stored=stored,
    )
    folds = load_folds(args.splits, "loo")
    workers = params["computing"]["cpu_workers"]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
            results = list(ex.map(_fold, folds))
    else:
        results = [_fold(f) for f in folds]
    out = pd.DataFrame([r for rows in results for r in rows])
    if not np.allclose(out.scale, out.scale_check, atol=1e-9):
        raise RuntimeError("difficulty scale differs from the cv stage")
    out = out.drop(columns="scale_check")
    out.insert(0, "model", args.model)
    out.insert(0, "data", args.train_data)
    path = Path(args.output_dir)
    path.mkdir(parents=True, exist_ok=True)
    out.to_csv(path / "predictions.csv", index=False)
    print(f"{args.train_data}/{args.model}: {len(out)} rows")


if __name__ == "__main__":
    main()
