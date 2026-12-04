"""
Per-province linear (affine) maps from Ptolemy's coordinates to modern coordinates.

Ptolemy compiled each province of Hispania (Geography II.4 Baetica, II.5 Lusitania, II.6
Tarraconensis) from different sources, so each province may have its own shift, scale and
rotation. ``ProvinceLinear`` fits one affine map per province by least squares

    [modern_lat, modern_lon] = [1, ptol_lat, ptol_lon] @ B_p

optionally shrunk towards the global map ``B`` (ridge penalty ``alpha * ||B_p - B||^2`` on
the slope terms, i.e. simple non-Bayesian partial pooling). ``alpha = 0`` gives independent
province maps; ``alpha -> inf`` gives the global linear map. Places whose province is unknown
use the global map.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DataConfig

PROVINCES = ("Baetica", "Lusitania", "Tarraconensis")
CENTER = np.array([40.0, 10.0])  # (lat, lon) centring of Ptolemy's coordinates


def province_of(df: pd.DataFrame, cols: DataConfig | None = None) -> np.ndarray:
    """Province of each row: the ``province`` column, else looked up in the expanded dataset."""
    from .hierarchical import _reference_tables

    cols = cols or DataConfig()
    _, expanded = _reference_tables()
    out = []
    for _, r in df.iterrows():
        prov = r.get("province") if "province" in r.index else None
        if (
            not isinstance(prov, str)
            and expanded is not None
            and r[cols.city_col] in expanded.index
        ):
            prov = expanded.loc[r[cols.city_col], "province"]
        out.append(prov if isinstance(prov, str) else "Unknown")
    return np.array(out, dtype=object)


def _design(x: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(x)), x - CENTER])


class ProvinceLinear:
    """One affine map per Ptolemaic province (optionally pooled towards the global map)."""

    def __init__(self, alpha: float = 0.0, min_places: int = 6, cols: DataConfig | None = None):
        self.alpha, self.min_places = alpha, min_places
        self.cols = cols or DataConfig()

    def _xy(self, df):
        c = self.cols
        x = df[[c.ptolemy_lat_col, c.ptolemy_lon_col]].to_numpy(float)
        y = (
            df[[c.modern_lat_col, c.modern_lon_col]].to_numpy(float)
            if c.modern_lat_col in df
            else None
        )
        return x, y

    def fit(self, df: pd.DataFrame) -> ProvinceLinear:
        x, y = self._xy(df)
        prov = province_of(df, self.cols)
        xd = _design(x)
        self.global_ = np.linalg.lstsq(xd, y, rcond=None)[0]  # (3, 2)
        self.coef_ = {}
        pen = np.diag([0.0, 1.0, 1.0]) * self.alpha  # intercept is not shrunk
        for p in sorted(set(prov)):
            s = prov == p
            if p == "Unknown" or s.sum() < self.min_places:
                continue
            xp_, yp = xd[s], y[s]
            self.coef_[p] = np.linalg.solve(xp_.T @ xp_ + pen, xp_.T @ yp + pen @ self.global_)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """``(n, 2)`` array of predicted (lat, lon)."""
        x, _ = self._xy(df)
        prov = province_of(df, self.cols)
        xd = _design(x)
        out = xd @ self.global_
        for p, coef in self.coef_.items():
            s = prov == p
            out[s] = xd[s] @ coef
        return out
