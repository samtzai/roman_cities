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


MODELS = {
    "linear": {"kind": "linear"},
    "province_pooled": {"kind": "province_linear", "alpha": 20.0},
}
UNC = {"levels": [0.8, 0.9]}


def cell(df, subset="all", model="province_pooled", posts=("none",), prior=None):
    """A ``run_cv.Cell`` on synthetic places (no geodata unless ``prior`` is given)."""
    from src.run_cv import Cell

    return Cell(df, subset, MODELS[model], UNC, 5, 42, posts, prior)


def run_all(df, splits=("loo", "spatial")):
    """Predictions and maps of the 2 data x 2 models x ``splits`` cells, like the cv stage."""
    from src.run_cv import run_cell
    from src.splits import make_splits

    preds, maps = [], {}
    for split in splits:
        folds = list(make_splits(df, 5, 2, split, 42, 10))
        for data, subset in (("d0_98", "original"), ("d1_241", "all")):
            for model in MODELS:
                p, m = run_cell(cell(df, subset, model), folds)
                for k, v in reversed({"split": split, "data": data, "model": model}.items()):
                    p.insert(0, k, v)
                preds.append(p)
                maps[split, data, model] = m
        raw = cell(df)
        raw.model_spec = None
        p, _ = run_cell(raw, folds)
        for k, v in reversed({"split": split, "data": "raw", "model": "raw"}.items()):
            p.insert(0, k, v)
        preds.append(p)
    import pandas as pd

    return pd.concat(preds, ignore_index=True), maps
