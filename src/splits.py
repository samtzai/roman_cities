"""
Stages ``make_splits`` / ``make_spatial_splits``: the outer folds shared by every experiment.

The folds are defined once on the whole universe of places, so all experiments (98-place or
241-place training, any model) are scored on exactly the same held-out places and can be
compared city by city. Leave-one-out (``loo``): every place is held out once - it measures how
well a *new city in an area with known cities* is placed. Deterministic, no seed.

Robustness only (``--kind spatial``, stage ``make_spatial_splits``): spatial blocks - k-means of
the real sites (ETRS89 / UTM 30N km) into ``cv.spatial.n_blocks`` clusters (~150 km across); each
block is held out once, so a place is predicted with no known place of its own block in the
training set. It measures extrapolation into an area without known places; it never replaces
leave-one-out (headline numbers, best method).

    python3 -m src.splits --data outputs/data/places.csv --output-dir outputs/splits
    python3 -m src.splits --kind spatial --data outputs/data/places.csv --output-dir outputs/splits
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import read_json, write_json

SPLITS = ("loo", "spatial")  # the first one is the headline evaluation


def make_splits(df: pd.DataFrame) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield ``(repeat, fold, train_idx, test_idx)`` (positional indices; 1-based ids)."""
    idx = np.arange(len(df))
    for i in idx:
        yield 1, int(i) + 1, np.delete(idx, i), np.array([i])


def build_splits(df: pd.DataFrame) -> dict:
    """The leave-one-out folds as a JSON-friendly dict (test indices only)."""
    return {
        "n": len(df),
        "cities": df.City.tolist(),
        "loo": [{"repeat": r, "fold": f, "test": te.tolist()} for r, f, _, te in make_splits(df)],
    }


def spatial_blocks(df: pd.DataFrame, n_blocks: int, seed: int) -> np.ndarray:
    """Block label (0..n_blocks-1) of every place: k-means of the real sites in UTM km."""
    from sklearn.cluster import KMeans

    from src.site_prior import to_km

    xy = to_km(df.Modern_Lat.to_numpy(float), df.Modern_Lon.to_numpy(float))
    km = KMeans(n_clusters=n_blocks, n_init=10, random_state=seed).fit(xy)
    return km.labels_.astype(int)


def build_spatial_splits(df: pd.DataFrame, n_blocks: int, seed: int) -> dict:
    """Spatial-block folds (one per block, test indices only) as a JSON-friendly dict."""
    labels = spatial_blocks(df, n_blocks, seed)
    folds = [
        {"repeat": 1, "fold": b + 1, "test": np.flatnonzero(labels == b).tolist()}
        for b in range(n_blocks)
    ]
    return {
        "n": len(df),
        "cities": df.City.tolist(),
        "block": labels.tolist(),
        "spatial": [f for f in folds if f["test"]],
    }


def load_folds(path: str | Path, split: str = "loo") -> list[tuple]:
    """Read ``splits.json`` back as ``(repeat, fold, train_idx, test_idx)``."""
    data = read_json(path)
    idx = np.arange(data["n"])
    folds = []
    for f in data[split]:
        test = np.asarray(f["test"], dtype=int)
        folds.append((f["repeat"], f["fold"], np.setdiff1d(idx, test), test))
    return folds


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--output-dir", default="outputs/splits")
    parser.add_argument("--kind", choices=SPLITS, default="loo")
    args = parser.parse_args(argv)
    df = pd.read_csv(args.data)
    if args.kind == "loo":
        splits = build_splits(df)
        write_json(splits, Path(args.output_dir) / "splits.json")
        print(f"{len(splits['loo'])} leave-one-out folds")
        return
    from src.utils.params import load_params

    params = load_params()
    sp = params["cv"]["spatial"]
    splits = build_spatial_splits(df, sp["n_blocks"], params["random_seed"])
    write_json(splits, Path(args.output_dir) / "spatial.json")
    sizes = [len(f["test"]) for f in splits["spatial"]]
    print(f"{len(sizes)} spatial blocks, {min(sizes)}-{max(sizes)} places each")


if __name__ == "__main__":
    main()
