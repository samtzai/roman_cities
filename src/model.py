"""
Affine maps from Ptolemy's coordinates to modern coordinates (fit/predict classes).

* ``LinearMap``      - one affine map for all of Hispania (the baseline):
  ``[lat, lon] = [1, ptol_lat - 40, ptol_lon - 10] @ B``.
* ``ProvinceLinear`` - one affine map per Ptolemaic province (Geography II.4 Baetica, II.5
  Lusitania, II.6 Tarraconensis), optionally shrunk towards the global map with a ridge penalty
  ``alpha * ||B_p - B||²`` on the slopes (non-Bayesian partial pooling). ``alpha = 0`` gives
  independent provinces; the intercept is never shrunk. Provinces with fewer than
  ``min_places`` training places, or unknown, use the global map.

Both serialise to plain dicts (``to_dict`` / ``from_dict``) for ``src/inference.py`` and for the
fitted-map records of the cv stage; ``average_models`` averages such records (jackknife mean).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CENTER = np.array([40.0, 10.0])  # (lat, lon) centring of Ptolemy's coordinates
PTOLEMY = ["Ptolemy_Lat", "Ptolemy_Lon"]
MODERN = ["Modern_Lat", "Modern_Lon"]


def design(df: pd.DataFrame) -> np.ndarray:
    """``[1, ptol_lat - 40, ptol_lon - 10]`` design matrix."""
    x = df[PTOLEMY].to_numpy(float)
    return np.column_stack([np.ones(len(x)), x - CENTER])


def _ols(xd: np.ndarray, y: np.ndarray, pen=None, prior=None) -> np.ndarray:
    """Least squares with an optional ridge penalty towards ``prior``."""
    a, b = xd.T @ xd, xd.T @ y
    if pen is not None:
        a, b = a + pen, b + pen @ prior
    return np.linalg.solve(a, b)


class LinearMap:
    """One global affine map (the baseline)."""

    kind = "linear"

    def __init__(self) -> None:
        self.coef_: np.ndarray | None = None

    def fit(self, df: pd.DataFrame) -> LinearMap:
        self.coef_ = _ols(design(df), df[MODERN].to_numpy(float))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """``(n, 2)`` array of predicted (lat, lon)."""
        if self.coef_ is None:
            raise RuntimeError("fit must be called before predict")
        return design(df) @ self.coef_

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "coef": self.coef_.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LinearMap:
        m = cls()
        m.coef_ = np.asarray(d["coef"], float)
        return m


class ProvinceLinear:
    """One affine map per Ptolemaic province, optionally pooled towards the global map."""

    kind = "province_linear"

    def __init__(self, alpha: float = 0.0, min_places: int = 6) -> None:
        self.alpha, self.min_places = float(alpha), int(min_places)
        self.global_: np.ndarray | None = None
        self.coef_: dict[str, np.ndarray] = {}

    def fit(self, df: pd.DataFrame) -> ProvinceLinear:
        xd, y = design(df), df[MODERN].to_numpy(float)
        prov = df["province"].fillna("Unknown").to_numpy()
        self.global_ = _ols(xd, y)
        pen = np.diag([0.0, 1.0, 1.0]) * self.alpha
        self.coef_ = {}
        for p in sorted(set(prov)):
            s = prov == p
            if p == "Unknown" or s.sum() < self.min_places:
                continue
            self.coef_[p] = _ols(xd[s], y[s], pen, self.global_)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """``(n, 2)`` array of predicted (lat, lon)."""
        if self.global_ is None:
            raise RuntimeError("fit must be called before predict")
        xd = design(df)
        prov = df["province"].fillna("Unknown").to_numpy()
        out = xd @ self.global_
        for p, coef in self.coef_.items():
            s = prov == p
            out[s] = xd[s] @ coef
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "alpha": self.alpha,
            "min_places": self.min_places,
            "global": self.global_.tolist(),
            "provinces": {p: c.tolist() for p, c in self.coef_.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ProvinceLinear:
        m = cls(d["alpha"], d["min_places"])
        m.global_ = np.asarray(d["global"], float)
        m.coef_ = {p: np.asarray(c, float) for p, c in d["provinces"].items()}
        return m


def build_model(spec: dict[str, Any]) -> LinearMap | ProvinceLinear:
    """Model from its ``params.yaml`` spec (``models.<name>``)."""
    kind = spec["kind"]
    if kind == "linear":
        return LinearMap()
    if kind == "province_linear":
        return ProvinceLinear(spec.get("alpha", 0.0), spec.get("min_places", 6))
    raise ValueError(f"Unknown model kind {kind!r}")


def model_from_dict(d: dict[str, Any]) -> LinearMap | ProvinceLinear:
    return {"linear": LinearMap, "province_linear": ProvinceLinear}[d["kind"]].from_dict(d)


def average_models(dicts: list[dict[str, Any]]) -> LinearMap | ProvinceLinear:
    """
    Mean of fitted maps (``to_dict`` records), e.g. the leave-one-out replicates (jackknife mean).

    Coefficients of an affine map are averaged element-wise; a province map is averaged over the
    replicates that fitted that province.
    """
    if not dicts:
        raise ValueError("no maps to average")
    first = dicts[0]
    if first["kind"] == "linear":
        out = LinearMap()
        out.coef_ = np.mean([np.asarray(d["coef"], float) for d in dicts], axis=0)
        return out
    out = ProvinceLinear(first["alpha"], first["min_places"])
    out.global_ = np.mean([np.asarray(d["global"], float) for d in dicts], axis=0)
    names = sorted({p for d in dicts for p in d["provinces"]})
    out.coef_ = {
        p: np.mean([np.asarray(d["provinces"][p], float) for d in dicts if p in d["provinces"]], 0)
        for p in names
    }
    return out
