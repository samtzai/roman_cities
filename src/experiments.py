"""
Compact experiment runner: compare models / datasets with repeated k-fold CV.

Unlike the full report pipeline (``src.cli``), this module does **no plotting, no PDF
and no network access**. It fits every selected model on the training folds, predicts the
held-out cities and writes three tidy CSV files, so that runs are fast and comparable:

* ``results_folds.csv`` - one row per (dataset, model, repeat, fold) with held-out metrics
* ``summary.csv``       - mean / std over folds and repeats, one row per (dataset, model)
* ``predictions.csv``   - one row per held-out city prediction (useful for residual analysis,
  e.g. joining terrain features later on)

Examples::

    python -m src.experiments                                   # default datasets, all models
    python -m src.experiments -d madrid98 muller98 -m polynomial1 rf xgboost
    python -m src.experiments --repeats 5 --split spatial --confident-learning
    python -m src.experiments --list
"""

import argparse
import contextlib
import io
import os
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

from .config import DATASETS, MODEL_ALIASES, AnalysisConfig
from .data_loader import DataLoader
from .model_factory import ModelFactory

EARTH_RADIUS_KM = 6371.0088
ORIGINAL = "Original"  # identity "model": raw Ptolemaic coordinates, the reference baseline


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km between two sets of (lat, lon) points in degrees."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def make_splits(
    df: pd.DataFrame,
    modern_cols: List[str],
    n_folds: int = 5,
    n_repeats: int = 1,
    split: str = "random",
    seed: int = 42,
):
    """
    Yield ``(repeat, fold, train_idx, test_idx)`` (positional indices).

    ``split="random"`` is plain shuffled k-fold. ``split="spatial"`` groups the cities into
    geographic blocks (k-means on the *modern* coordinates) and keeps whole blocks together,
    which avoids the optimistic bias of random k-fold when neighbouring cities share the same
    local distortion of Ptolemy's map.
    """
    for repeat in range(n_repeats):
        if split == "random":
            splitter = KFold(n_splits=n_folds, shuffle=True, random_state=seed + repeat)
            folds = splitter.split(df)
        elif split == "spatial":
            n_blocks = min(len(df) // 2, 3 * n_folds)
            blocks = KMeans(n_clusters=n_blocks, n_init=10, random_state=seed + repeat).fit_predict(
                df[modern_cols].values
            )
            folds = GroupKFold(n_splits=n_folds).split(df, groups=blocks)
        else:
            raise ValueError(f"Unknown split strategy: {split!r} (use 'random' or 'spatial')")
        for fold, (train_idx, test_idx) in enumerate(folds, start=1):
            yield repeat + 1, fold, train_idx, test_idx


def _fit_predict(factory: ModelFactory, model_cfg, train_df, test_df, cols) -> tuple:
    """Fit one model on ``train_df`` and predict ``test_df``; returns (lat, lon, cl_info)."""
    x_test = test_df[[cols.ptolemy_lat_col, cols.ptolemy_lon_col]].values
    if model_cfg is None:  # Original coordinates
        return x_test[:, 0], x_test[:, 1], None
    with contextlib.redirect_stdout(io.StringIO()):  # the fit_* functions are very chatty
        result = factory.create_model(model_cfg, train_df, output_path=None)
    predictor, cl_info = factory.unpack_result(result)
    lat, lon = factory.predict_coordinates(predictor, x_test)
    return np.asarray(lat), np.asarray(lon), cl_info


def _metrics(test_df, lat_pred, lon_pred, cols) -> Dict[str, float]:
    true_lat = test_df[cols.modern_lat_col].values
    true_lon = test_df[cols.modern_lon_col].values
    err_km = haversine_km(true_lat, true_lon, lat_pred, lon_pred)
    return {
        "n_test": len(test_df),
        "mae_km": float(err_km.mean()),
        "median_km": float(np.median(err_km)),
        "rmse_km": float(np.sqrt((err_km**2).mean())),
        "max_km": float(err_km.max()),
        "mae_lat_deg": mean_absolute_error(true_lat, lat_pred),
        "mae_lon_deg": mean_absolute_error(true_lon, lon_pred),
        "r2_lat": r2_score(true_lat, lat_pred) if len(test_df) > 1 else np.nan,
        "r2_lon": r2_score(true_lon, lon_pred) if len(test_df) > 1 else np.nan,
    }


def run_experiment(
    datasets: Optional[Dict[str, str]] = None,
    models: Optional[Iterable[str]] = None,
    n_folds: int = 5,
    n_repeats: int = 1,
    split: str = "random",
    confident_learning: bool = False,
    seed: int = 42,
    output_dir: Optional[str] = "outs/experiments",
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """
    Run the experiment grid ``datasets x models x (repeats x folds)``.

    Args:
        datasets: ``{name: excel_path}``. Defaults to ``AnalysisConfig().input_files``.
        models: model aliases (keys of ``MODEL_ALIASES``). Defaults to all models.
        n_folds / n_repeats / split / seed: cross-validation setup (see ``make_splits``).
        confident_learning: filter outlier cities from each *training* fold (the held-out
            fold is never filtered, so metrics stay comparable across settings).
        output_dir: where to write the CSV files (``None`` to skip writing).

    Returns:
        ``{"folds": ..., "summary": ..., "predictions": ...}`` DataFrames.
    """
    config = AnalysisConfig()
    config.confident_learning.enabled = confident_learning
    config.confident_learning.cv_folds = n_folds
    config.confident_learning.random_state = seed
    datasets = datasets or config.input_files
    model_cfgs = {ORIGINAL: None}
    for alias in models or list(MODEL_ALIASES):
        model_cfgs[MODEL_ALIASES[alias]] = config.models[MODEL_ALIASES[alias]]

    cols = config.data
    factory = ModelFactory(config.data, config.confident_learning)
    loader = DataLoader(config.data)
    fold_rows, pred_rows = [], []

    for ds_name, path in datasets.items():
        df = loader.load_data(path).reset_index(drop=True)
        splits = list(
            make_splits(
                df, [cols.modern_lat_col, cols.modern_lon_col], n_folds, n_repeats, split, seed
            )
        )
        for model_name, model_cfg in model_cfgs.items():
            for repeat, fold, train_idx, test_idx in splits:
                train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
                lat, lon, cl_info = _fit_predict(factory, model_cfg, train_df, test_df, cols)
                row = dict(dataset=ds_name, model=model_name, repeat=repeat, fold=fold)
                row.update(_metrics(test_df, lat, lon, cols))
                row["n_removed"] = cl_info["total_removed_count"] if cl_info else 0
                fold_rows.append(row)
                pred_rows.append(
                    pd.DataFrame(
                        {
                            "dataset": ds_name,
                            "model": model_name,
                            "repeat": repeat,
                            "fold": fold,
                            "city": test_df[cols.city_col].values,
                            "true_lat": test_df[cols.modern_lat_col].values,
                            "true_lon": test_df[cols.modern_lon_col].values,
                            "pred_lat": lat,
                            "pred_lon": lon,
                            "err_km": haversine_km(
                                test_df[cols.modern_lat_col].values,
                                test_df[cols.modern_lon_col].values,
                                lat,
                                lon,
                            ),
                        }
                    )
                )
            if verbose:
                last = [
                    r for r in fold_rows if r["dataset"] == ds_name and r["model"] == model_name
                ]
                mean_mae = np.mean([r["mae_km"] for r in last])
                print(f"[{ds_name}] {model_name:<24} MAE {mean_mae:8.1f} km")

    folds = pd.DataFrame(fold_rows)
    summary = (
        folds.groupby(["dataset", "model"], sort=False)
        .agg(
            mae_km=("mae_km", "mean"),
            mae_km_std=("mae_km", "std"),
            median_km=("median_km", "mean"),
            rmse_km=("rmse_km", "mean"),
            max_km=("max_km", "max"),
            mae_lat_deg=("mae_lat_deg", "mean"),
            mae_lon_deg=("mae_lon_deg", "mean"),
            r2_lat=("r2_lat", "mean"),
            r2_lon=("r2_lon", "mean"),
            n_removed=("n_removed", "mean"),
        )
        .reset_index()
        .sort_values(["dataset", "mae_km"])
    )
    out = {
        "folds": folds,
        "summary": summary,
        "predictions": pd.concat(pred_rows, ignore_index=True),
    }

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out["folds"].to_csv(f"{output_dir}/results_folds.csv", index=False)
        out["summary"].to_csv(f"{output_dir}/summary.csv", index=False)
        out["predictions"].to_csv(f"{output_dir}/predictions.csv", index=False)
    return out


def _resolve_datasets(names: Optional[List[str]]) -> Optional[Dict[str, str]]:
    """Map dataset names (keys of DATASETS) or Excel paths to ``{name: path}``."""
    if not names:
        return None
    resolved = {}
    for name in names:
        path = DATASETS.get(name, name)
        resolved[name if name in DATASETS else os.path.splitext(os.path.basename(path))[0]] = path
    return resolved


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "-d", "--datasets", nargs="+", help="dataset names (see --list) or Excel paths"
    )
    parser.add_argument(
        "-m", "--models", nargs="+", choices=list(MODEL_ALIASES), help="default: all"
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--repeats", type=int, default=1, help="repeat the k-fold with new shuffles"
    )
    parser.add_argument("--split", choices=["random", "spatial"], default="random")
    parser.add_argument(
        "--confident-learning", action="store_true", help="filter outliers in each training fold"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", default="outs/experiments")
    parser.add_argument("--list", action="store_true", help="list available datasets and models")
    args = parser.parse_args(argv)

    if args.list:
        print("Datasets:", ", ".join(f"{k} ({v})" for k, v in DATASETS.items()))
        print("Models:  ", ", ".join(f"{k} ({v})" for k, v in MODEL_ALIASES.items()))
        return

    results = run_experiment(
        datasets=_resolve_datasets(args.datasets),
        models=args.models,
        n_folds=args.folds,
        n_repeats=args.repeats,
        split=args.split,
        confident_learning=args.confident_learning,
        seed=args.seed,
        output_dir=args.output,
    )
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print("\nHeld-out summary (mean over folds and repeats):")
        print(results["summary"].to_string(index=False))
    print(f"\nCSV files written to {args.output}/")


if __name__ == "__main__":
    main()
