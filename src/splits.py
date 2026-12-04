"""
Stage ``make_splits``: cross-validation folds shared by every experiment.

The folds are defined once on the whole universe of places, so all experiments (98-place or
241-place training, any model or cleaning) are scored on exactly the same held-out places and
can be compared city by city.

* ``random``  - shuffled K-fold, a new shuffle per repeat (seed ``random_seed + repeat``);
* ``spatial`` - k-means blocks on the *modern* coordinates, whole blocks held out
  (``GroupKFold``), which is the honest test for finding a site with no known neighbours.

    python3 -m src.splits --data outputs/data/places.csv --output-dir outputs/splits
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import GroupKFold, KFold

from src.utils.io import read_json, write_json
from src.utils.params import load_params

SPLITS = ("random", "spatial")
MODERN = ["Modern_Lat", "Modern_Lon"]


def make_splits(
    df: pd.DataFrame,
    n_folds: int = 5,
    n_repeats: int = 1,
    split: str = "random",
    seed: int = 42,
    n_blocks: int | None = None,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield ``(repeat, fold, train_idx, test_idx)`` with positional indices (1-based ids)."""
    for repeat in range(n_repeats):
        if split == "random":
            folds = KFold(n_splits=n_folds, shuffle=True, random_state=seed + repeat).split(df)
        elif split == "spatial":
            k = n_blocks or min(len(df) // 2, 3 * n_folds)
            blocks = KMeans(n_clusters=k, n_init=10, random_state=seed + repeat).fit_predict(
                df[MODERN].to_numpy()
            )
            folds = GroupKFold(n_splits=n_folds).split(df, groups=blocks)
        else:
            raise ValueError(f"Unknown split {split!r} (use 'random' or 'spatial')")
        for fold, (train_idx, test_idx) in enumerate(folds, start=1):
            yield repeat + 1, fold, train_idx, test_idx


def build_splits(df: pd.DataFrame, cv: dict, seed: int) -> dict:
    """All folds of both strategies as a JSON-friendly dict (test indices only)."""
    out = {"n": len(df), "cities": df.City.tolist()}
    for split in SPLITS:
        out[split] = [
            {"repeat": r, "fold": f, "test": te.tolist()}
            for r, f, _, te in make_splits(
                df, cv["n_folds"], cv["n_repeats"], split, seed, cv.get("spatial_blocks")
            )
        ]
    return out


def load_folds(path: str | Path, split: str) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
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
    args = parser.parse_args(argv)
    params = load_params()
    df = pd.read_csv(args.data)
    splits = build_splits(df, params["cv"], params["random_seed"])
    write_json(splits, Path(args.output_dir) / "splits.json")
    print(f"{len(splits['random'])} random and {len(splits['spatial'])} spatial folds")


if __name__ == "__main__":
    main()
