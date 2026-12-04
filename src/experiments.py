"""
Compact experiment runner: compare models / datasets with repeated k-fold CV.

Unlike the full report pipeline (``src.cli``), this module does **no plotting, no PDF
and no network access**. It fits every selected model on the training folds, predicts the
held-out cities and writes tidy CSV files, so that runs are fast and comparable:

* ``results_folds.csv`` - one row per (dataset, model, post, repeat, fold) with held-out metrics
* ``summary.csv``       - one row per (dataset, model, post): MAE / median / p90 km, conformal
  80/90 % radii and coverage, paired Wilcoxon p-value vs the linear baseline
* ``predictions.csv``   - one row per held-out city prediction
* ``outliers.csv``      - (when >= 2 editions are run) cities failing in all editions vs one

Optional geographic post-processing (``--post coast prior``, see ``src/site_prior.py``) needs
the cached land mask / DEM: ``python -m src.site_prior download``.

Examples::

    python -m src.experiments                                   # muller98 + fused_mean98
    python -m src.experiments -d madrid98 muller98 -m polynomial1 rf xgboost
    python -m src.experiments --repeats 5 --split spatial --post prior -m polynomial1
    python -m src.experiments -d madrid98 greacus98 muller98 -m polynomial1   # + outliers
    python -m src.experiments -d hispania_expanded --eval-original98 -m polynomial1
    python -m src.experiments --list
"""

import argparse
import contextlib
import io
import os
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.cluster import KMeans
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GroupKFold, KFold

from .config import DATASETS, EXPERIMENT_DATASETS, MODEL_ALIASES, AnalysisConfig
from .data_loader import DataLoader
from .editions import EDITIONS_98
from .model_factory import ModelFactory
from .site_prior import SitePriorDataMissing, make_post
from .uncertainty import GROUP, conformal_radii, persistent_outliers

EARTH_RADIUS_KM = 6371.0088
ORIGINAL = "Original"  # identity "model": raw Ptolemaic coordinates
BASELINE = "1st Degree Polynomial"  # linear map: reference for the paired Wilcoxon tests

# Hierarchical Bayesian models (src/hierarchical.py): alias -> (model name, constructor kwargs).
# Not in the default model list (each fold runs NUTS); select them with ``-m hbayes ...``.
HBAYES_MODELS = {
    "hbayes": ("Hierarchical Bayes", {"pool": True, "heavy": True}),
    "hbayes_global": ("Hierarchical Bayes (global affine)", {"pool": False, "heavy": True}),
    "hbayes_gauss": ("Hierarchical Bayes (no heavy tail)", {"pool": True, "heavy": False}),
}
# Per-province affine maps (src/province_linear.py): alias -> (model name, kwargs).
PROVINCE_MODELS = {
    "province": ("Per-province linear", {"alpha": 0.0}),
    "province_pooled": ("Per-province linear (pooled)", {"alpha": 20.0}),
}
CRED_COLS = ["cr80_km", "cr90_km", "sxx", "syy", "sxy"]


class HBayesSpec:
    """Marker for a hierarchical Bayesian model in the experiment grid."""

    def __init__(self, name, num_warmup=500, num_samples=500, seed=0, **kwargs):
        self.name, self.kwargs = name, kwargs
        self.num_warmup, self.num_samples, self.seed = num_warmup, num_samples, seed


class ProvinceSpec:
    """Marker for a per-province linear model in the experiment grid."""

    def __init__(self, name, **kwargs):
        self.name, self.kwargs = name, kwargs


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
    """
    Fit one model on ``train_df`` and predict both folds.

    Returns ``(test_lat, test_lon, train_lat, train_lon, cl_info)``; the training-fold
    predictions are needed to calibrate post-processing (e.g. the site prior).
    """
    ptol = [cols.ptolemy_lat_col, cols.ptolemy_lon_col]
    x_test, x_train = test_df[ptol].values, train_df[ptol].values
    if isinstance(model_cfg, HBayesSpec):
        from .hierarchical import HierarchicalBayes

        hb = HierarchicalBayes(
            num_warmup=model_cfg.num_warmup,
            num_samples=model_cfg.num_samples,
            seed=model_cfg.seed,
            cols=cols,
            **model_cfg.kwargs,
        ).fit(train_df)
        te, tr = hb.predict(test_df), hb.predict(train_df)
        extra = te[CRED_COLS].reset_index(drop=True)
        return (
            te.pred_lat.values,
            te.pred_lon.values,
            tr.pred_lat.values,
            tr.pred_lon.values,
            {"hbayes": extra},
        )
    if isinstance(model_cfg, ProvinceSpec):
        from .province_linear import ProvinceLinear

        pl = ProvinceLinear(cols=cols, **model_cfg.kwargs).fit(train_df)
        te, tr = pl.predict(test_df), pl.predict(train_df)
        return te[:, 0], te[:, 1], tr[:, 0], tr[:, 1], None
    if model_cfg is None:  # Original coordinates
        return x_test[:, 0], x_test[:, 1], x_train[:, 0], x_train[:, 1], None
    with contextlib.redirect_stdout(io.StringIO()):  # the fit_* functions are very chatty
        result = factory.create_model(model_cfg, train_df, output_path=None)
    predictor, cl_info = factory.unpack_result(result)
    lat, lon = factory.predict_coordinates(predictor, x_test)
    tr_lat, tr_lon = factory.predict_coordinates(predictor, x_train)
    return np.asarray(lat), np.asarray(lon), np.asarray(tr_lat), np.asarray(tr_lon), cl_info


def _post_process(post, train_df, tr_lat, tr_lon, lat, lon, cols):
    """Calibrate a post-processor on the training fold and apply it to the test fold."""
    post.fit(
        train_df[cols.modern_lat_col].values, train_df[cols.modern_lon_col].values, tr_lat, tr_lon
    )
    return post.apply(lat, lon)


def _metrics(test_df, lat_pred, lon_pred, cols) -> Dict[str, float]:
    true_lat = test_df[cols.modern_lat_col].values
    true_lon = test_df[cols.modern_lon_col].values
    err_km = haversine_km(true_lat, true_lon, lat_pred, lon_pred)
    return {
        "n_test": len(test_df),
        "mae_km": float(err_km.mean()),
        "median_km": float(np.median(err_km)),
        "p90_km": float(np.quantile(err_km, 0.9)),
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
    post: Sequence[str] = ("none",),
    geo=None,
    prior_lambda: float = 0.5,
    eval_original98: bool = False,
    hb_samples: int = 500,
) -> Dict[str, pd.DataFrame]:
    """
    Run the experiment grid ``datasets x models x post-processing x (repeats x folds)``.

    Args:
        datasets: ``{name: path or DataFrame}``. Defaults to ``config.EXPERIMENT_DATASETS``
            (muller98 and the fused consensus of the three editions).
        models: model aliases (keys of ``MODEL_ALIASES``). Defaults to all models. The raw
            coordinates (``Original``) and the linear baseline are always included.
        n_folds / n_repeats / split / seed: cross-validation setup (see ``make_splits``).
        confident_learning: filter outlier cities from each *training* fold (the held-out
            fold is never filtered, so metrics stay comparable across settings).
        post: post-processing variants among ``none``, ``coast`` and ``prior``
            (``none`` is always evaluated too, as the reference).
        geo: optional ``site_prior.GeoData`` (default: loaded from ``data/external``).
        prior_lambda: weight of the terrain term of the site prior.
        eval_original98: on datasets with an ``is_original98`` column (expanded views), train
            on all rows of the training folds but score only the original 98 cities, so the
            metrics are comparable with the 98-city datasets.
        hb_samples: NUTS warm-up and posterior samples per fold of the ``hbayes*`` models.
        output_dir: where to write the CSV files (``None`` to skip writing).

    Returns:
        ``{"folds", "summary", "predictions", "conformal"}`` DataFrames, plus ``"outliers"``
        when two or more of the 98-city editions are evaluated.
    """
    config = AnalysisConfig()
    config.confident_learning.enabled = confident_learning
    config.confident_learning.cv_folds = n_folds
    config.confident_learning.random_state = seed
    datasets = datasets or {name: DATASETS[name] for name in EXPERIMENT_DATASETS}
    model_cfgs = {ORIGINAL: None, BASELINE: config.models[BASELINE]}
    for alias in models or list(MODEL_ALIASES):
        if alias in HBAYES_MODELS:
            name, kwargs = HBAYES_MODELS[alias]
            model_cfgs[name] = HBayesSpec(name, hb_samples, hb_samples, seed, **kwargs)
        elif alias in PROVINCE_MODELS:
            name, kwargs = PROVINCE_MODELS[alias]
            model_cfgs[name] = ProvinceSpec(name, **kwargs)
        else:
            model_cfgs[MODEL_ALIASES[alias]] = config.models[MODEL_ALIASES[alias]]
    posts = ["none"] + [p for p in dict.fromkeys(post) if p != "none"]
    post_objs = {}
    for p in posts[1:]:
        post_objs[p] = make_post(p, geo, lam=prior_lambda)

    cols = config.data
    factory = ModelFactory(config.data, config.confident_learning)
    loader = DataLoader(config.data)
    fold_rows, pred_rows = [], []

    for ds_name, path in datasets.items():
        df = path.copy() if isinstance(path, pd.DataFrame) else loader.load_data(path)
        df = df.reset_index(drop=True)
        splits = list(
            make_splits(
                df, [cols.modern_lat_col, cols.modern_lon_col], n_folds, n_repeats, split, seed
            )
        )
        if eval_original98 and "is_original98" in df:
            keep = df["is_original98"].astype(bool).values
            splits = [(r, f, tr, te[keep[te]]) for r, f, tr, te in splits if keep[te].any()]
        for model_name, model_cfg in model_cfgs.items():
            for repeat, fold, train_idx, test_idx in splits:
                train_df, test_df = df.iloc[train_idx], df.iloc[test_idx]
                lat0, lon0, tr_lat, tr_lon, cl_info = _fit_predict(
                    factory, model_cfg, train_df, test_df, cols
                )
                cred = cl_info.pop("hbayes") if cl_info and "hbayes" in cl_info else None
                cl_info = cl_info or None
                for p in posts:
                    if p == "none" or model_cfg is None:  # never post-process raw coordinates
                        lat, lon = lat0, lon0
                        if p != "none":
                            continue
                    else:
                        lat, lon = _post_process(
                            post_objs[p], train_df, tr_lat, tr_lon, lat0, lon0, cols
                        )
                    row = dict(dataset=ds_name, model=model_name, post=p, repeat=repeat, fold=fold)
                    row.update(_metrics(test_df, lat, lon, cols))
                    row["n_removed"] = cl_info["total_removed_count"] if cl_info else 0
                    fold_rows.append(row)
                    true_lat = test_df[cols.modern_lat_col].values
                    true_lon = test_df[cols.modern_lon_col].values
                    pred = pd.DataFrame(
                        {
                            "dataset": ds_name,
                            "model": model_name,
                            "post": p,
                            "repeat": repeat,
                            "fold": fold,
                            "city": test_df[cols.city_col].values,
                            "true_lat": true_lat,
                            "true_lon": true_lon,
                            "pred_lat": lat,
                            "pred_lon": lon,
                            "err_km": haversine_km(true_lat, true_lon, lat, lon),
                        }
                    )
                    if cred is not None and p == "none":  # credible regions of the posterior
                        pred = pd.concat([pred, cred.set_index(pred.index)], axis=1)
                    pred_rows.append(pred)
            if verbose:
                for p in posts:
                    last = [
                        r["mae_km"]
                        for r in fold_rows
                        if r["dataset"] == ds_name and r["model"] == model_name and r["post"] == p
                    ]
                    if last:
                        print(f"[{ds_name}] {model_name:<24} {p:<6} MAE {np.mean(last):8.1f} km")

    folds = pd.DataFrame(fold_rows)
    predictions = pd.concat(pred_rows, ignore_index=True)
    out = {
        "folds": folds,
        "summary": summarize(folds, predictions),
        "predictions": predictions,
        "conformal": conformal_radii(predictions),
    }
    out["summary"] = out["summary"].merge(out["conformal"], on=GROUP, how="left")
    if "cr90_km" in predictions:
        out["summary"] = out["summary"].merge(credible_coverage(predictions), on=GROUP, how="left")
    eds = [d for d in datasets if d in EDITIONS_98]
    if len(eds) >= 2:
        out["outliers"] = persistent_outliers(predictions, eds, BASELINE, "none")

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out["folds"].to_csv(f"{output_dir}/results_folds.csv", index=False)
        out["summary"].to_csv(f"{output_dir}/summary.csv", index=False)
        out["predictions"].to_csv(f"{output_dir}/predictions.csv", index=False)
        if "outliers" in out:
            out["outliers"].to_csv(f"{output_dir}/outliers.csv", index=False)
    return out


def credible_coverage(predictions: pd.DataFrame) -> pd.DataFrame:
    """Mean credible radius ``cr{80,90}_km`` and empirical coverage ``ccov{80,90}`` per group."""
    p = predictions.dropna(subset=["cr90_km"])
    g = p.assign(ccov80=p.err_km <= p.cr80_km, ccov90=p.err_km <= p.cr90_km).groupby(
        GROUP, sort=False
    )
    return g[["cr80_km", "ccov80", "cr90_km", "ccov90"]].mean().reset_index()


def summarize(folds: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """
    One row per (dataset, model, post).

    ``mae_km``, ``median_km`` and ``p90_km`` are computed on the pooled out-of-fold predictions
    of each repeat and averaged over repeats (``mae_km_std``: std over repeats). The degree /
    R2 metrics are fold means. ``wilcoxon_p`` is a paired Wilcoxon signed-rank test of the
    per-city errors (mean over repeats) against the linear baseline without post-processing on
    the same dataset (NaN for the baseline itself).
    """
    pooled = (
        predictions.groupby(GROUP + ["repeat"], sort=False)
        .err_km.agg(mae_km="mean", median_km="median", p90_km=lambda e: e.quantile(0.9))
        .groupby(level=GROUP, sort=False)
    )
    summary = pooled.mean()
    summary["mae_km_std"] = pooled.mae_km.std()
    rest = folds.groupby(GROUP, sort=False).agg(
        rmse_km=("rmse_km", "mean"),
        max_km=("max_km", "max"),
        mae_lat_deg=("mae_lat_deg", "mean"),
        mae_lon_deg=("mae_lon_deg", "mean"),
        r2_lat=("r2_lat", "mean"),
        r2_lon=("r2_lon", "mean"),
        n_removed=("n_removed", "mean"),
    )
    summary = summary.join(rest).reset_index()

    per_city = predictions.groupby(GROUP + ["city"]).err_km.mean()
    pvals = []
    for _, row in summary.iterrows():
        key = (row.dataset, row.model, row.post)
        ref_key = (row.dataset, BASELINE, "none")
        if key == ref_key or ref_key not in per_city.index.droplevel("city"):
            pvals.append(np.nan)
            continue
        a, b = per_city.loc[key], per_city.loc[ref_key].reindex(per_city.loc[key].index)
        pvals.append(float(wilcoxon(a, b).pvalue) if np.any(a.values != b.values) else 1.0)
    summary["wilcoxon_p"] = pvals
    return summary.sort_values(["dataset", "mae_km"]).reset_index(drop=True)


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
        "-m",
        "--models",
        nargs="+",
        choices=list(MODEL_ALIASES) + list(HBAYES_MODELS) + list(PROVINCE_MODELS),
        help="default: all except the hbayes* models (NUTS per fold, slower)",
    )
    parser.add_argument(
        "--hb-samples", type=int, default=500, help="NUTS warm-up = samples per fold (hbayes)"
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument(
        "--repeats", type=int, default=1, help="repeat the k-fold with new shuffles"
    )
    parser.add_argument("--split", choices=["random", "spatial"], default="random")
    parser.add_argument(
        "--confident-learning", action="store_true", help="filter outliers in each training fold"
    )
    parser.add_argument(
        "--post",
        nargs="+",
        choices=["none", "coast", "prior"],
        default=["none"],
        help="post-processing of the predictions (needs `python -m src.site_prior download`)",
    )
    parser.add_argument("--prior-lambda", type=float, default=0.5, help="terrain weight")
    parser.add_argument(
        "--eval-original98",
        action="store_true",
        help="expanded datasets: train on all rows, score only the original 98 cities",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("-o", "--output", default="outs/experiments")
    parser.add_argument("--list", action="store_true", help="list available datasets and models")
    args = parser.parse_args(argv)

    if args.list:
        print("Datasets:", ", ".join(f"{k} ({v})" for k, v in DATASETS.items()))
        print("Models:  ", ", ".join(f"{k} ({v})" for k, v in MODEL_ALIASES.items()))
        return

    try:
        results = _run_from_args(args)
    except SitePriorDataMissing as e:  # clear message instead of a traceback
        raise SystemExit(f"error: {e}") from None
    cols = [
        "dataset",
        "model",
        "post",
        "mae_km",
        "median_km",
        "p90_km",
        "mae_km_std",
        "r80_km",
        "cov80",
        "r90_km",
        "cov90",
        "wilcoxon_p",
    ]
    cols += [c for c in ("cr90_km", "ccov90") if c in results["summary"]]
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print("\nHeld-out summary (pooled out-of-fold errors, mean over repeats):")
        print(results["summary"][cols].to_string(index=False))
        if "outliers" in results:
            o = results["outliers"]
            print("\nCities failing in all editions / in a single edition:")
            print(o[o.category != ""].to_string(index=False))
    print(f"\nCSV files written to {args.output}/")


def _run_from_args(args):
    return run_experiment(
        datasets=_resolve_datasets(args.datasets),
        models=args.models,
        n_folds=args.folds,
        n_repeats=args.repeats,
        split=args.split,
        confident_learning=args.confident_learning,
        seed=args.seed,
        output_dir=args.output,
        post=args.post,
        prior_lambda=args.prior_lambda,
        eval_original98=args.eval_original98,
        hb_samples=args.hb_samples,
    )


if __name__ == "__main__":
    main()
