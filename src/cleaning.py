"""
Confident learning for regression: find training places whose modern position disagrees with
Ptolemy's coordinates much more than the others (copying errors, wrong identifications) and
drop or down-weight them before fitting.

All cleaners work on **one training fold**: the residuals come from an inner K-fold inside that
fold (``oof_errors``), so the held-out places are never seen or touched.

* ``none``      - keep everything;
* ``robust_z``  - robust z-score of the out-of-fold error in km,
  ``z = (e - median) / (1.4826 * MAD)``; places with ``z > tau`` are dropped
  (``action: drop``) or down-weighted with Huber-type weights ``w = tau / z``
  (``action: downweight``). At most ``max_remove_frac`` of the fold is affected (largest ``z``
  first);
* ``cleanlab``  - ``cleanlab.regression.learn.CleanLearning`` with a linear regression of the
  modern latitude and longitude on Ptolemy's coordinates (union of both label-issue sets),
  capped the same way. Needs the optional ``cleanlab`` dependency (dev group).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.metrics import haversine_km
from src.model import MODERN, PTOLEMY

MAD_TO_SIGMA = 1.4826


def oof_errors(
    df: pd.DataFrame, make_model: Callable[[], Any], n_folds: int = 5, seed: int = 0
) -> np.ndarray:
    """Out-of-fold haversine error (km) of every row of ``df`` (inner K-fold)."""
    err = np.zeros(len(df))
    k = min(n_folds, len(df))
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(df):
        pred = make_model().fit(df.iloc[tr]).predict(df.iloc[te])
        t = df.iloc[te]
        err[te] = haversine_km(t.Modern_Lat, t.Modern_Lon, pred[:, 0], pred[:, 1])
    return err


def robust_z(err: np.ndarray) -> np.ndarray:
    """Robust z-score (median / MAD) of non-negative errors."""
    med = np.median(err)
    mad = MAD_TO_SIGMA * np.median(np.abs(err - med))
    return (err - med) / mad if mad > 0 else np.zeros_like(err)


@dataclass
class CleaningResult:
    """Per-row training weights (0 = dropped), flags and the score used to rank the rows."""

    weights: np.ndarray
    flagged: np.ndarray
    score: np.ndarray

    @property
    def n_flagged(self) -> int:
        return int(self.flagged.sum())


def _cap(flagged: np.ndarray, score: np.ndarray, max_frac: float) -> np.ndarray:
    """Keep at most ``max_frac`` of the rows flagged (highest score first)."""
    k = int(np.floor(max_frac * len(flagged)))
    if flagged.sum() <= k:
        return flagged
    keep = np.zeros_like(flagged)
    order = np.argsort(-np.where(flagged, score, -np.inf))[:k]
    keep[order] = True
    return keep


class NoCleaning:
    method = "none"

    def fit_apply(self, df: pd.DataFrame, oof_err: np.ndarray) -> CleaningResult:
        n = len(df)
        return CleaningResult(np.ones(n), np.zeros(n, bool), np.zeros(n))


class RobustResidualCleaner:
    """Drop or down-weight places with a robust z-score of their out-of-fold error above tau."""

    method = "robust_z"

    def __init__(self, tau: float = 3.0, max_remove_frac: float = 0.1, action: str = "drop"):
        if action not in ("drop", "downweight"):
            raise ValueError(f"action must be 'drop' or 'downweight', not {action!r}")
        self.tau, self.max_remove_frac, self.action = float(tau), float(max_remove_frac), action

    def fit_apply(self, df: pd.DataFrame, oof_err: np.ndarray) -> CleaningResult:
        z = robust_z(np.asarray(oof_err, float))
        flagged = _cap(z > self.tau, z, self.max_remove_frac)
        w = np.ones(len(df))
        if self.action == "drop":
            w[flagged] = 0.0
        else:
            w[flagged] = self.tau / z[flagged]
        return CleaningResult(w, flagged, z)


class CleanlabCleaner:
    """cleanlab ``CleanLearning`` on latitude and longitude separately (union of issues)."""

    method = "cleanlab"

    def __init__(self, n_folds: int = 5, max_remove_frac: float = 0.1, seed: int = 0):
        self.n_folds, self.max_remove_frac, self.seed = n_folds, float(max_remove_frac), seed

    def fit_apply(self, df: pd.DataFrame, oof_err: np.ndarray) -> CleaningResult:
        try:
            from cleanlab.regression.learn import CleanLearning
        except ImportError as e:  # pragma: no cover - optional dependency
            raise ImportError("cleaning method 'cleanlab' needs `uv sync --group dev`") from e
        from sklearn.linear_model import LinearRegression

        x = df[PTOLEMY].to_numpy(float)
        flagged = np.zeros(len(df), bool)
        quality = np.ones(len(df))
        for col in MODERN:
            cl = CleanLearning(LinearRegression(), cv_n_folds=self.n_folds, seed=self.seed)
            issues = cl.find_label_issues(x, df[col].to_numpy(float))
            flagged |= issues["is_label_issue"].to_numpy(bool)
            quality = np.minimum(quality, issues["label_quality"].to_numpy(float))
        score = 1.0 - quality
        flagged = _cap(flagged, score, self.max_remove_frac)
        w = np.where(flagged, 0.0, 1.0)
        return CleaningResult(w, flagged, score)


def build_cleaner(spec: dict[str, Any], seed: int = 0):
    """Cleaner from its ``params.yaml`` spec (``cleaning.<name>``)."""
    method = spec.get("method", "none")
    if method == "none":
        return NoCleaning()
    if method == "robust_z":
        return RobustResidualCleaner(
            spec.get("tau", 3.0), spec.get("max_remove_frac", 0.1), spec.get("action", "drop")
        )
    if method == "cleanlab":
        return CleanlabCleaner(spec.get("inner_folds", 5), spec.get("max_remove_frac", 0.1), seed)
    raise ValueError(f"Unknown cleaning method {method!r}")
