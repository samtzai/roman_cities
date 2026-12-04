"""
Uncertainty and outlier diagnostics computed from out-of-fold predictions
(the ``predictions`` table of ``src.experiments``).

* ``conformal_radii``     - split-conformal radius (km) for 80 / 90 % coverage and its
  empirical coverage: for every (repeat, fold) the radius is the conformal quantile of the
  held-out errors of the *other* folds of that repeat, and coverage is measured on the fold.
* ``persistent_outliers`` - per-city error in each edition; cities that fail in *all*
  editions (wrong identification or an error in Ptolemy's source) vs. in only one edition
  (likely a copying / transcription error in that edition).
"""

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

GROUP = ["dataset", "model", "post"]


def conformal_quantile(errors: np.ndarray, level: float) -> float:
    """Finite-sample split-conformal quantile of non-negative errors."""
    n = len(errors)
    q = min(1.0, np.ceil((n + 1) * level) / n)
    return float(np.quantile(errors, q))


def conformal_radii(
    predictions: pd.DataFrame, levels: Iterable[float] = (0.8, 0.9), group: Sequence[str] = GROUP
) -> pd.DataFrame:
    """Mean conformal radius ``r{80,90}_km`` and coverage ``cov{80,90}`` per group."""
    rows = []
    group = [g for g in group if g in predictions.columns]
    for key, g in predictions.groupby(group, sort=False):
        acc = {lv: ([], []) for lv in levels}
        for (rep, fold), test in g.groupby(["repeat", "fold"]):
            cal = g.loc[(g.repeat == rep) & (g.fold != fold), "err_km"].to_numpy()
            if len(cal) == 0:
                continue
            for lv in levels:
                r = conformal_quantile(cal, lv)
                acc[lv][0].append(r)
                acc[lv][1].append(float((test.err_km <= r).mean()))
        row = dict(zip(group, key if isinstance(key, tuple) else (key,)))
        for lv in levels:
            pct = int(round(lv * 100))
            row[f"r{pct}_km"] = float(np.mean(acc[lv][0])) if acc[lv][0] else np.nan
            row[f"cov{pct}"] = float(np.mean(acc[lv][1])) if acc[lv][1] else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def persistent_outliers(
    predictions: pd.DataFrame,
    editions: Sequence[str],
    model: str,
    post: str = "none",
    radius_km: float = None,
    spread_km: float = 60.0,
) -> pd.DataFrame:
    """
    Classify cities by their mean held-out error in each edition.

    Args:
        editions: dataset names of the editions to compare (>= 2).
        model / post: which predictions to use.
        radius_km: failure threshold; default = the 90 % conformal radius pooled over editions.
        spread_km: an edition-specific failure needs ``max - min`` error above this value.

    Returns:
        One row per city with the per-edition errors and a ``category`` column:
        ``"all editions"``, ``"single edition: <name>"`` or ``""``.
    """
    p = predictions[
        predictions.dataset.isin(editions)
        & (predictions.model == model)
        & (predictions.post == post)
    ]
    if p.dataset.nunique() < 2:
        raise ValueError("persistent_outliers needs predictions for at least two editions")
    eds = [e for e in editions if e in set(p.dataset)]
    if radius_km is None:
        radius_km = float(conformal_radii(p, levels=(0.9,), group=["model"])["r90_km"].iloc[0])
    err = p.groupby(["city", "dataset"]).err_km.mean().unstack("dataset")[eds]
    out = err.copy()
    out["mean_km"], out["min_km"], out["max_km"] = (
        err.mean(axis=1),
        err.min(axis=1),
        err.max(axis=1),
    )
    out["n_failing"] = (err > radius_km).sum(axis=1)
    out["radius_km"] = radius_km
    worst = err.idxmax(axis=1)
    single = ((out.max_km - out.min_km) > spread_km) & (out.max_km > radius_km / 2)
    out["category"] = ""
    out.loc[single, "category"] = "single edition: " + worst[single]
    out.loc[out.n_failing == len(eds), "category"] = "all editions"
    return out.sort_values("mean_km", ascending=False).reset_index()
