"""
Regional projections: spherical Lambert azimuthal equal-area (LAEA) centred on each region.

The sphere has the radius used by ``src.metrics.haversine_km``, so a distance in the projected
plane is consistent with the error metrics (scale distortion < 1 % within ~700 km of the centre,
a few % at 1500 km). ``Laea`` is a small immutable object: ``forward`` maps (lat, lon) degrees
to (x, y) km and ``inverse`` goes back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.metrics import EARTH_RADIUS_KM

KM_PER_DEG = np.pi / 180.0 * EARTH_RADIUS_KM  # one degree of arc, km


@dataclass(frozen=True)
class Laea:
    """LAEA projection centred on ``(lat0, lon0)`` (degrees), output in km."""

    lat0: float
    lon0: float

    def forward(self, lat, lon) -> np.ndarray:
        """``(n, 2)`` array of (x, y) km."""
        phi, lam = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
        p0, dl = np.radians(self.lat0), lam - np.radians(self.lon0)
        k = np.sqrt(2.0 / (1.0 + np.sin(p0) * np.sin(phi) + np.cos(p0) * np.cos(phi) * np.cos(dl)))
        x = EARTH_RADIUS_KM * k * np.cos(phi) * np.sin(dl)
        y = EARTH_RADIUS_KM * k * (np.cos(p0) * np.sin(phi) - np.sin(p0) * np.cos(phi) * np.cos(dl))
        return np.column_stack([x, y])

    def inverse(self, xy) -> tuple[np.ndarray, np.ndarray]:
        """``(lat, lon)`` degrees of an ``(n, 2)`` array of km."""
        xy = np.asarray(xy, float)
        x, y = xy[:, 0] / EARTH_RADIUS_KM, xy[:, 1] / EARTH_RADIUS_KM
        rho = np.hypot(x, y)
        c = 2.0 * np.arcsin(np.clip(rho / 2.0, 0.0, 1.0))
        p0 = np.radians(self.lat0)
        safe = np.where(rho == 0, 1.0, rho)
        phi = np.arcsin(np.clip(np.cos(c) * np.sin(p0) + y * np.sin(c) * np.cos(p0) / safe, -1, 1))
        lam = np.radians(self.lon0) + np.arctan2(
            x * np.sin(c), rho * np.cos(p0) * np.cos(c) - y * np.sin(p0) * np.sin(c)
        )
        return np.degrees(phi), np.degrees(lam)


def region_centres(
    places, key: str = "region_id", step: float = 1.0
) -> dict[str, tuple[float, float]]:
    """
    ``{region: (lat0, lon0)}``: centroid of the modern sites rounded to ``step`` degrees.

    A projection centre is a geometric constant, not a fitted quantity; rounding it to whole
    degrees makes it insensitive to any single place.
    """
    g = places.groupby(key)[["Modern_Lat", "Modern_Lon"]].mean()
    return {r: (round(la / step) * step, round(lo / step) * step) for r, (la, lo) in g.iterrows()}
