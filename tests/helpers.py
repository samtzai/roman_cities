"""Synthetic places shared by the tests (no files, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd

PROVINCES = ("Baetica", "Lusitania", "Tarraconensis")
MAPS = {
    "Baetica": np.array([[37.5, -5.0], [0.9, 0.1], [-0.1, 0.70]]),
    "Lusitania": np.array([[38.5, -7.0], [0.8, 0.2], [-0.2, 0.75]]),
    "Tarraconensis": np.array([[40.0, -3.0], [0.7, -0.1], [-0.15, 0.80]]),
}


def synthetic_places(n: int = 120, noise_deg: float = 0.0, seed: int = 0) -> pd.DataFrame:
    """Places following one affine map per province (plus optional Gaussian noise)."""
    rng = np.random.default_rng(seed)
    prov = np.array(PROVINCES)[np.arange(n) % 3]
    plat, plon = rng.uniform(36, 44, n), rng.uniform(4, 18, n)
    xd = np.column_stack([np.ones(n), plat - 40, plon - 10])
    y = np.stack([xd[i] @ MAPS[p] for i, p in enumerate(prov)])
    y = y + rng.normal(0, noise_deg, y.shape)
    orig = np.arange(n) < n // 2
    conf = np.where(orig, "curated", rng.choice(["certain", "probable", "uncertain"], n))
    return pd.DataFrame(
        {
            "City": [f"P{i}" for i in range(n)],
            "catalogue_id": [f"2.0{4 + i % 3}.{i:02d}" for i in range(n)],
            "Ptolemy_Lat": plat,
            "Ptolemy_Lon": plon,
            "Ptolemy_Lat_Xi": plat,
            "Ptolemy_Lon_Xi": plon,
            "Modern_Lat": y[:, 0],
            "Modern_Lon": y[:, 1],
            "province": prov,
            "is_original98": orig,
            "confidence": conf,
            "place_type": "city",
            "recension_gap_deg": rng.exponential(0.2, n),
            "source_group": np.where(orig, "original", conf),
        }
    )
