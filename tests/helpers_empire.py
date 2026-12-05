"""Synthetic empire places (two regions, three provinces) shared by the empire tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.empire.projection import KM_PER_DEG, Laea

CENTRES = {"R1": (40.0, 0.0), "R2": (38.0, 25.0)}
# (region, province) -> affine map [1, lon-15, lat-38] -> region-projected (x, y) in degrees of arc
MAPS = {
    ("R1", "A"): np.array([[0.2, -0.3], [0.80, 0.05], [-0.05, 0.90]]),
    ("R1", "B"): np.array([[-0.4, 0.1], [0.70, -0.05], [0.10, 0.95]]),
    ("R2", "C"): np.array([[0.1, 0.2], [0.60, 0.10], [-0.10, 0.85]]),
}
BOX = {"R1": (-8.0, 36.0, 6.0, 44.0), "R2": (20.0, 34.0, 30.0, 42.0)}  # lon0, lat0, lon1, lat1


def synthetic_empire(n: int = 180, noise_deg: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Places that follow one affine map per province in their region's projection."""
    rng = np.random.default_rng(seed)
    keys = list(MAPS)
    rows = []
    for i in range(n):
        region, province = keys[i % len(keys)]
        lon0, lat0, lon1, lat1 = BOX[region]
        plon, plat = rng.uniform(lon0, lon1) + 15, rng.uniform(lat0, lat1)
        xd = np.array([1.0, plon - 15, plat - 38])
        xy = (xd @ MAPS[(region, province)] + rng.normal(0, noise_deg, 2)) * KM_PER_DEG
        lat, lon = Laea(*CENTRES[region]).inverse(xy[None, :])
        rows.append(
            {
                "City": f"P{i}",
                "catalogue_id": f"2.0{i % 3}.{i:03d}",
                "Ptolemy_Lat": plat,
                "Ptolemy_Lon": plon,
                "Modern_Lat": float(lat[0]),
                "Modern_Lon": float(lon[0]),
                "province": province,
                "region_id": region,
                "region": f"Region {region}",
                "empire_status": "inside",
                "place_type": ["city", "river_mouth", "cape", "port"][i % 4],
                "confidence": ["certain", "probable", "uncertain"][i % 3],
                "recension_gap_deg": float(rng.exponential(0.2)),
                "site_id": i,
            }
        )
    return pd.DataFrame(rows)


MODELS = {
    "global": {"levels": []},
    "region": {"levels": ["region"], "alpha_region": 1.0, "min_region": 10},
    "province_pooled": {
        "levels": ["region", "province"],
        "alpha_region": 1.0,
        "alpha_province": 1.0,
        "min_region": 10,
        "min_province": 5,
    },
}
