"""
Out-of-fold errors of a model and their robust z-score.

``oof_errors`` runs an inner K-fold (fixed seed, so it is deterministic) on a training set and
returns the held-out error of every row in km. It feeds

* the per-city uncertainty radii (``src/uncertainty.py``), calibrated on training places only;
* the ``suspects`` stage: ``robust_z`` flags places whose out-of-fold error is far above the
  rest (copying errors, wrong identifications) for a human review list.

Nothing here changes a model: confident-learning style cleaning (drop places with a large robust
z before fitting) was tried and gave no robust gain, so it is not part of the pipeline.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.metrics import haversine_km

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
