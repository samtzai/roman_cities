"""
Regional land / terrain prior (post-processing), the empire version of ``SitePrior``.

Same idea as ``src/site_prior.py``: each predicted position is replaced by the posterior mean of

    N(site | prediction, sigma)  x  1[site on land]  x  (p_city(terrain) / p_land(terrain))^lam

over a grid of candidate sites around it, but everything is learned **per region** and computed
in the region's LAEA projection: ``sigma`` from the training residuals of that region, ``p_city``
a KDE of (elevation, slope) at its training sites, ``p_land`` the same at random land points of
the region (a Roman city in the Nile valley is low and flat *for Egypt*; in Gaul, for Gaul).
Regions with fewer than ``min_places`` training places keep the model's prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from src.empire.geo import EmpireGeo, RegionGeo


def _terrain_features(geo: RegionGeo, lat, lon) -> np.ndarray:
    t = geo.terrain.sample(lat, lon)
    return np.vstack([t["elev_m"] / 1000.0, np.log1p(t["slope_deg"])])


class RegionPrior:
    """Prior of one region (see module docstring); ``fit`` on training places, then ``apply``."""

    def __init__(
        self,
        geo: RegionGeo,
        lam: float = 0.5,
        radius_km: float = 75.0,
        step_km: float = 5.0,
        n_land: int = 3000,
        seed: int = 0,
    ) -> None:
        self.geo, self.lam = geo, lam
        off = np.arange(-radius_km, radius_km + 1e-9, step_km)
        gx, gy = np.meshgrid(off, off)
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        self.grid = grid[np.hypot(grid[:, 0], grid[:, 1]) <= radius_km]
        la, lo = geo.random_land_points(n_land, seed)
        self.kde_land = gaussian_kde(_terrain_features(geo, la, lo))
        self.sigma_km: float | None = None
        self.kde_city: gaussian_kde | None = None

    def fit(self, true_lat, true_lon, pred_lat, pred_lon) -> RegionPrior:
        """Calibrate on training places: residual scale and terrain density of real sites."""
        r = self.geo.proj.forward(true_lat, true_lon) - self.geo.proj.forward(pred_lat, pred_lon)
        self.sigma_km = float(np.sqrt((r**2).sum(axis=1).mean() / 2))
        self.kde_city = gaussian_kde(_terrain_features(self.geo, true_lat, true_lon))
        return self

    def apply(self, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        if self.sigma_km is None:
            raise RuntimeError("RegionPrior.fit must be called before apply")
        pts = self.geo.proj.forward(lat, lon)
        out = pts.copy()
        for i, p in enumerate(pts):
            cand = p + self.grid
            ok = self.geo.land.contains_km(cand)
            if not ok.any():
                continue
            cand, off = cand[ok], self.grid[ok]
            score = -(off**2).sum(axis=1) / (2 * self.sigma_km**2)
            if self.lam:
                f = _terrain_features(self.geo, *self.geo.proj.inverse(cand))
                score = score + self.lam * (
                    np.log(self.kde_city(f) + 1e-12) - np.log(self.kde_land(f) + 1e-12)
                )
            w = np.exp(score - score.max())
            out[i] = (cand * w[:, None]).sum(axis=0) / w.sum()
        return self.geo.proj.inverse(out)


class EmpirePrior:
    """One ``RegionPrior`` per region, fitted on demand from the training places of a fold."""

    def __init__(
        self, geo: EmpireGeo, regions: pd.DataFrame, min_places: int = 15, **prior_kwargs
    ) -> None:
        self.geo, self.regions = geo, regions.set_index("region_id")
        self.min_places, self.kwargs = int(min_places), prior_kwargs
        self._static: dict[str, RegionPrior] = {}

    def _prior(self, region_id: str) -> RegionPrior:
        if region_id not in self._static:  # the land KDE does not depend on the fold: keep it
            geo = self.geo.region(region_id, self.regions.loc[region_id])
            self._static[region_id] = RegionPrior(geo, **self.kwargs)
        return self._static[region_id]

    def warm(self) -> None:
        """Build the static part (terrain, land, land KDE) of every region (before forking)."""
        for r in self.regions.index:
            self._prior(r)

    def apply(
        self, train: pd.DataFrame, p_train: np.ndarray, test: pd.DataFrame, p_test: np.ndarray
    ) -> np.ndarray:
        """Prior-corrected ``(n, 2)`` (lat, lon) of ``test`` (only its regions are fitted)."""
        out = np.array(p_test, float, copy=True)
        for r in sorted(set(test.region_id)):
            s = (train.region_id == r).to_numpy()
            if s.sum() < self.min_places:
                continue
            prior = self._prior(r).fit(
                train.Modern_Lat[s], train.Modern_Lon[s], p_train[s, 0], p_train[s, 1]
            )
            m = (test.region_id == r).to_numpy()
            lat, lon = prior.apply(p_test[m, 0], p_test[m, 1])
            out[m] = np.column_stack([lat, lon])
        return out
