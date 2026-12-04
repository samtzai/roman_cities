"""Synthetic, network-free geodata shared by the tests."""

import math

import numpy as np
import pytest
from shapely.geometry import box

from src.site_prior import GeoData, Land, Terrain

LAND_BOX = (-6.0, 38.0, -2.0, 42.0)  # lon_min, lat_min, lon_max, lat_max
ZOOM, X0, Y0 = 7, 61, 46


def _pixel_lonlat(shape):
    n = 2**ZOOM * 256
    cols = np.arange(shape[1]) + 0.5 + X0 * 256
    rows = np.arange(shape[0]) + 0.5 + Y0 * 256
    lon = cols / n * 360 - 180
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * rows / n))))
    return np.meshgrid(lon, lat)


@pytest.fixture(scope="session")
def geo() -> GeoData:
    """Land = a 4x4 degree box; terrain = rough mountains west of -4 deg, flat plain east."""
    shape = (5 * 256, 4 * 256)
    lon, lat = _pixel_lonlat(shape)
    rng = np.random.default_rng(0)
    mountains = 1200 + 400 * np.sin(lon * 40) * np.cos(lat * 40) + rng.normal(0, 50, shape)
    elev = np.where(lon < -4.0, mountains, 200.0)
    return GeoData(Land(box(*LAND_BOX)), Terrain(elev, ZOOM, X0, Y0), land_sample_bbox=LAND_BOX)
