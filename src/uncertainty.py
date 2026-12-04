"""
Uncertainty: per-city confidence radii (``CityUncertainty``) and, for the legacy runner,
diagnostics computed from out-of-fold predictions (the ``predictions`` table of
``src.experiments``).

* ``CityUncertainty``     - per-city 80 / 90 % radii from **training-fold** residuals only
  (normalised split-conformal, see the class docstring) and a confidence level
  ``alta`` / ``media`` / ``baja``.

* ``conformal_radii``     - split-conformal radius (km) for 80 / 90 % coverage and its
  empirical coverage: for every (repeat, fold) the radius is the conformal quantile of the
  held-out errors of the *other* folds of that repeat, and coverage is measured on the fold.
* ``persistent_outliers`` - per-city error in each edition; cities that fail in *all*
  editions (wrong identification or an error in Ptolemy's source) vs. in only one edition
  (likely a copying / transcription error in that edition).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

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
        row = dict(zip(group, key if isinstance(key, tuple) else (key,), strict=True))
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
    err = p.pivot_table(index="city", columns="dataset", values="err_km", aggfunc="mean")[eds]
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


# ----------------------------------------------------------------------------- per city
FEATURES = ("log_gap", "log_knn", "log_nbr_err", "is_new", "low_conf")
DEFAULT_FEATURES = ("log_gap", "log_nbr_err", "is_new", "low_conf")
LEVEL_NAMES = ("alta", "media", "baja")
_LON_SCALE = np.cos(np.radians(40.0))


def _ptolemy_xy(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack(
        [df.Ptolemy_Lat.to_numpy(float), df.Ptolemy_Lon.to_numpy(float) * _LON_SCALE]
    )


def difficulty_features(
    df: pd.DataFrame,
    ref: pd.DataFrame,
    k: int = 5,
    exclude_self: bool = False,
    ref_err: np.ndarray | None = None,
) -> np.ndarray:
    """
    Features that make a place harder to locate, relative to the training places ``ref``.

    * ``log_gap``  - disagreement between Ptolemy's manuscript traditions (degrees, log1p);
    * ``log_knn``  - mean distance in Ptolemy's frame to the ``k`` nearest training places
      (extrapolation: a place with no known neighbours is less certain);
    * ``log_nbr_err`` - mean out-of-fold error (km, log) of those ``k`` nearest training places
      (``ref_err``): Ptolemy's distortions are local, so badly placed neighbours announce a badly
      placed city;
    * ``is_new``   - not one of the 98 curated cities;
    * ``low_conf`` - identification ``probable`` or ``uncertain``.
    """
    tree = cKDTree(_ptolemy_xy(ref))
    kk = min(k + int(exclude_self), len(ref))
    d, idx = tree.query(_ptolemy_xy(df), k=kk)
    if d.ndim == 1:
        d, idx = d[:, None], idx[:, None]
    if exclude_self:
        d, idx = d[:, 1:], idx[:, 1:]
    nbr = np.zeros(len(df)) if ref_err is None else np.asarray(ref_err, float)[idx].mean(axis=1)
    gap = df.get("recension_gap_deg", pd.Series(0.0, index=df.index)).fillna(0.0)
    is_new = ~df.get("is_original98", pd.Series(True, index=df.index)).astype(bool)
    conf = df.get("confidence", pd.Series("curated", index=df.index))
    return np.column_stack(
        [
            np.log1p(gap.to_numpy(float)),
            np.log1p(d.mean(axis=1)),
            np.log1p(nbr),
            is_new.to_numpy(float),
            conf.isin(["probable", "uncertain"]).to_numpy(float),
        ]
    )


class CityUncertainty:
    """
    Per-city prediction radius with a target coverage (normalised split-conformal).

    Fitted on one training fold with the inner out-of-fold errors ``e_j`` of its places:

    1. a ridge regression of ``log(e_j + 5 km)`` on ``difficulty_features`` (for the training
       places: relative to the other training places) gives a difficulty
       scale ``s_j`` (relative to the median place, clipped to ``clip``); ``adaptive=False``
       uses ``s = 1`` for everybody (plain split-conformal);
    2. the conformal quantile ``q_L`` of the normalised scores ``e_j / s_j`` at each level L;
    3. a held-out place ``i`` gets ``radius_L = q_L * s_i``.

    ``features`` selects the difficulty features (default ``DEFAULT_FEATURES``; ``log_knn`` is
    left out because under spatial CV it inflates every radius without ranking the errors).
    The confidence level is ``alta`` / ``media`` / ``baja`` by the tertiles of the 90 % radius
    of the training places. ``pit`` gives the fraction of calibration scores below a place's
    score, used for the reliability curve. Nothing from the held-out places is used to fit.
    """

    def __init__(
        self,
        levels: Iterable[float] = (0.8, 0.9),
        adaptive: bool = True,
        ridge: float = 0.1,
        k_neighbors: int = 5,
        clip: tuple[float, float] = (0.5, 2.0),
        offset_km: float = 5.0,
        features: Iterable[str] = DEFAULT_FEATURES,
    ) -> None:
        self.levels = tuple(float(lv) for lv in levels)
        self.features = tuple(features)
        unknown = set(self.features) - set(FEATURES)
        if unknown:
            raise ValueError(f"unknown uncertainty features {sorted(unknown)}")
        self._cols = [FEATURES.index(f) for f in self.features]
        self.adaptive, self.ridge, self.k = adaptive, float(ridge), int(k_neighbors)
        self.clip, self.offset_km = tuple(clip), float(offset_km)

    # -- fitting
    def _raw_scale(self, f: np.ndarray) -> np.ndarray:
        return np.exp(self.intercept_ + ((f - self.mu_) / self.sd_) @ self.beta_)

    def _scale_from_features(self, f: np.ndarray) -> np.ndarray:
        if not self.adaptive:
            return np.ones(len(f))
        return np.clip(self._raw_scale(f) / self.ref_scale_, *self.clip)

    def fit(self, train: pd.DataFrame, oof_err: np.ndarray) -> CityUncertainty:
        err = np.asarray(oof_err, float)
        self.ref_ = train[["Ptolemy_Lat", "Ptolemy_Lon"]].reset_index(drop=True)
        self.ref_err_ = err
        f = difficulty_features(train, train, self.k, True, err)[:, self._cols]
        self.mu_, self.sd_ = f.mean(axis=0), f.std(axis=0)
        self.sd_[self.sd_ == 0] = 1.0
        z = (f - self.mu_) / self.sd_
        y = np.log(err + self.offset_km)
        self.intercept_ = float(y.mean())
        a = z.T @ z + self.ridge * len(z) * np.eye(z.shape[1])
        self.beta_ = np.linalg.solve(a, z.T @ (y - self.intercept_))
        self.ref_scale_ = float(np.median(self._raw_scale(f)))
        s = self._scale_from_features(f)
        self.cal_scores_ = np.sort(err / s)
        self.q_ = {lv: conformal_quantile(self.cal_scores_, lv) for lv in self.levels}
        self.q_global_ = {lv: conformal_quantile(err, lv) for lv in self.levels}
        r90 = s * self.q_[max(self.levels)]
        self.thresholds_ = (float(np.quantile(r90, 1 / 3)), float(np.quantile(r90, 2 / 3)))
        return self

    # -- prediction
    def scale(self, df: pd.DataFrame) -> np.ndarray:
        f = difficulty_features(df, self.ref_, self.k, ref_err=self.ref_err_)[:, self._cols]
        return self._scale_from_features(f)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Radii (km) per level, plain-conformal radii and the confidence level."""
        s = self.scale(df)
        out = {"scale": s}
        for lv in self.levels:
            pct = int(round(100 * lv))
            out[f"radius_{pct}"] = s * self.q_[lv]
            out[f"radius_{pct}_global"] = np.full(len(df), self.q_global_[lv])
        r = s * self.q_[max(self.levels)]
        t1, t2 = self.thresholds_
        out["confidence_level"] = np.where(r <= t1, "alta", np.where(r <= t2, "media", "baja"))
        return pd.DataFrame(out, index=df.index)

    def pit(self, df: pd.DataFrame, err: np.ndarray) -> np.ndarray:
        """Fraction of calibration scores strictly below each place's normalised error."""
        score = np.asarray(err, float) / self.scale(df)
        return np.searchsorted(self.cal_scores_, score, side="left") / len(self.cal_scores_)

    # -- serialisation (src/inference.py)
    def to_dict(self) -> dict[str, Any]:
        keys = ("levels", "adaptive", "ridge", "k", "clip", "offset_km", "features", "intercept_")
        d = {k: getattr(self, k) for k in keys}
        d.update(
            mu=self.mu_.tolist(),
            sd=self.sd_.tolist(),
            beta=self.beta_.tolist(),
            ref_scale=self.ref_scale_,
            q={str(k): v for k, v in self.q_.items()},
            q_global={str(k): v for k, v in self.q_global_.items()},
            thresholds=list(self.thresholds_),
            ref=self.ref_.to_dict(orient="list"),
            cal_scores=self.cal_scores_.tolist(),
            ref_err=self.ref_err_.tolist(),
        )
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> CityUncertainty:
        u = cls(
            d["levels"],
            d["adaptive"],
            d["ridge"],
            d["k"],
            tuple(d["clip"]),
            d["offset_km"],
            d["features"],
        )
        u.intercept_, u.ref_scale_ = d["intercept_"], d["ref_scale"]
        u.mu_, u.sd_, u.beta_ = (np.asarray(d[k], float) for k in ("mu", "sd", "beta"))
        u.q_ = {float(k): v for k, v in d["q"].items()}
        u.q_global_ = {float(k): v for k, v in d["q_global"].items()}
        u.thresholds_ = tuple(d["thresholds"])
        u.ref_ = pd.DataFrame(d["ref"])
        u.cal_scores_ = np.asarray(d["cal_scores"], float)
        u.ref_err_ = np.asarray(d["ref_err"], float)
        return u
