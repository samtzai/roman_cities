"""
Empire-wide affine maps from Ptolemy's coordinates to modern coordinates.

``EmpireAffine`` generalises the Hispania models (``src/model.py``) to a hierarchy
``empire -> region -> province`` with partial pooling:

* **empire** - one affine map ``[lon, lat] = [1, ptol_lon - 15, ptol_lat - 38] @ B`` over all
  training places (the baseline, ``levels=[]``);
* **region** (a Ptolemaic regional map, e.g. Gaul or Asia Minor) - an affine map fitted in the
  region's own LAEA projection (km), with a ridge penalty ``alpha_region * ||B_r - B_0||²`` on
  the slopes towards ``B_0``, the affine approximation of the empire map *in that projection*;
* **province** (a catalogue chapter, e.g. Narbonensis) - the same, shrunk towards its region.

The intercept is never penalised. Regions / provinces with fewer than ``min_region`` /
``min_province`` training places use their parent's map. Targets are scaled to degrees of arc
(km / 111.2) so that the alphas have the meaning they have in ``params.yaml`` for Hispania.
Serialises to plain dicts (``to_dict`` / ``from_dict``); ``average_models`` gives the mean map of
leave-one-out replicates (jackknife).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.empire.projection import KM_PER_DEG, Laea

CENTER = np.array([15.0, 38.0])  # (lon, lat) centring of Ptolemy's coordinates
PTOLEMY = ["Ptolemy_Lon", "Ptolemy_Lat"]
LEVELS = ("region", "province")
_PEN = np.diag([0.0, 1.0, 1.0])


def design(df: pd.DataFrame) -> np.ndarray:
    """``[1, ptol_lon - 15, ptol_lat - 38]`` design matrix."""
    return np.column_stack([np.ones(len(df)), df[PTOLEMY].to_numpy(float) - CENTER])


def _ols(xd: np.ndarray, y: np.ndarray, alpha: float = 0.0, prior=None) -> np.ndarray:
    """Least squares with a ridge penalty ``alpha`` on the slopes towards ``prior``."""
    a, b = xd.T @ xd, xd.T @ y
    if alpha > 0:
        a, b = a + alpha * _PEN, b + alpha * _PEN @ prior
    return np.linalg.solve(a, b)


class EmpireAffine:
    """Hierarchical affine map with a regional projection (see module docstring)."""

    kind = "empire_affine"

    def __init__(
        self,
        centres: dict[str, tuple[float, float]],
        levels: tuple[str, ...] = (),
        alpha_region: float = 10.0,
        alpha_province: float = 10.0,
        min_region: int = 15,
        min_province: int = 8,
    ) -> None:
        unknown = set(levels) - set(LEVELS)
        if unknown or ("province" in levels and "region" not in levels):
            raise ValueError(f"levels must be [], [region] or [region, province]; got {levels}")
        self.centres = {r: (float(c[0]), float(c[1])) for r, c in centres.items()}
        self.levels = tuple(levels)
        self.alpha_region, self.alpha_province = float(alpha_region), float(alpha_province)
        self.min_region, self.min_province = int(min_region), int(min_province)
        self.global_: np.ndarray | None = None
        self.regions_: dict[str, np.ndarray] = {}
        self.provinces_: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ helpers
    def projection(self, region: str) -> Laea:
        lat0, lon0 = self.centres[region]
        return Laea(lat0, lon0)

    @staticmethod
    def _key(region: str, province: str) -> str:
        return f"{region}|{province}"

    def _target(self, region: str, df: pd.DataFrame) -> np.ndarray:
        """Modern sites in the region's projection, in degrees of arc."""
        return self.projection(region).forward(df.Modern_Lat, df.Modern_Lon) / KM_PER_DEG

    # ------------------------------------------------------------------ fit / predict
    def fit(self, df: pd.DataFrame) -> EmpireAffine:
        xd = design(df)
        self.global_ = _ols(xd, df[["Modern_Lon", "Modern_Lat"]].to_numpy(float))
        self.regions_, self.provinces_ = {}, {}
        if not self.levels:
            return self
        region = df.region_id.to_numpy()
        province = df.province.to_numpy()
        for r in sorted(set(region)):
            s = region == r
            if s.sum() < self.min_region or r not in self.centres:
                continue
            proj = self.projection(r)
            g = self.global_predict(xd[s])
            base = _ols(xd[s], proj.forward(g[:, 1], g[:, 0]) / KM_PER_DEG)  # empire map, local
            y = self._target(r, df[s])
            self.regions_[r] = _ols(xd[s], y, self.alpha_region, base)
            if "province" not in self.levels:
                continue
            for p in sorted(set(province[s])):
                sp = s & (province == p)
                if sp.sum() >= self.min_province:
                    self.provinces_[self._key(r, p)] = _ols(
                        xd[sp], self._target(r, df[sp]), self.alpha_province, self.regions_[r]
                    )
        return self

    def global_predict(self, xd: np.ndarray) -> np.ndarray:
        """Empire map: ``(n, 2)`` array of (lon, lat) degrees."""
        return xd @ self.global_

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """``(n, 2)`` array of predicted (lat, lon)."""
        if self.global_ is None:
            raise RuntimeError("fit must be called before predict")
        xd = design(df)
        g = self.global_predict(xd)
        out = np.column_stack([g[:, 1], g[:, 0]])
        region = df.region_id.to_numpy() if "region_id" in df else np.full(len(df), "")
        province = df.province.to_numpy() if "province" in df else np.full(len(df), "")
        for r, b in self.regions_.items():
            s = region == r
            if not s.any():
                continue
            xy = np.zeros((s.sum(), 2))
            xy[:] = (xd[s] @ b) * KM_PER_DEG
            ps = province[s]
            for p in set(ps):
                k = self._key(r, p)
                if k in self.provinces_:
                    m = ps == p
                    xy[m] = (xd[s][m] @ self.provinces_[k]) * KM_PER_DEG
            lat, lon = self.projection(r).inverse(xy)
            out[s] = np.column_stack([lat, lon])
        return out

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "centres": {r: list(c) for r, c in self.centres.items()},
            "levels": list(self.levels),
            "alpha_region": self.alpha_region,
            "alpha_province": self.alpha_province,
            "min_region": self.min_region,
            "min_province": self.min_province,
            "global": self.global_.tolist(),
            "regions": {r: b.tolist() for r, b in self.regions_.items()},
            "provinces": {k: b.tolist() for k, b in self.provinces_.items()},
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EmpireAffine:
        m = cls(
            d["centres"],
            tuple(d["levels"]),
            d["alpha_region"],
            d["alpha_province"],
            d["min_region"],
            d["min_province"],
        )
        m.global_ = np.asarray(d["global"], float)
        m.regions_ = {r: np.asarray(b, float) for r, b in d["regions"].items()}
        m.provinces_ = {k: np.asarray(b, float) for k, b in d["provinces"].items()}
        return m


def build_model(spec: dict[str, Any], centres: dict[str, tuple[float, float]]) -> EmpireAffine:
    """Model from its ``params.yaml`` spec (``empire.models.<name>``)."""
    keys = ("alpha_region", "alpha_province", "min_region", "min_province")
    return EmpireAffine(centres, tuple(spec["levels"]), **{k: spec[k] for k in keys if k in spec})


def average_models(dicts: list[dict[str, Any]]) -> EmpireAffine:
    """Mean of fitted maps (jackknife mean); a region / province is averaged over its fits."""
    if not dicts:
        raise ValueError("no maps to average")
    first = dicts[0]
    out = EmpireAffine.from_dict(first)
    out.global_ = np.mean([np.asarray(d["global"], float) for d in dicts], axis=0)
    for name, attr in (("regions", "regions_"), ("provinces", "provinces_")):
        names = sorted({k for d in dicts for k in d[name]})
        setattr(
            out,
            attr,
            {
                k: np.mean([np.asarray(d[name][k], float) for d in dicts if k in d[name]], axis=0)
                for k in names
            },
        )
    return out
