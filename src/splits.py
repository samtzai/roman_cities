"""
Stage ``make_splits``: the leave-one-out folds shared by every experiment.

The folds are defined once on the whole universe of places, so all experiments (98-place or
241-place training, any model) are scored on exactly the same held-out places and can be
compared city by city. Leave-one-out (``loo``): every place is held out once - it measures how
well a *new city in an area with known cities* is placed. Deterministic, no seed.

    python3 -m src.splits --data outputs/data/places.csv --output-dir outputs/splits
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.io import read_json, write_json

SPLITS = ("loo",)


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
    args = parser.parse_args(argv)
    df = pd.read_csv(args.data)
    splits = build_splits(df)
    write_json(splits, Path(args.output_dir) / "splits.json")
    print(f"{len(splits['loo'])} leave-one-out folds")


if __name__ == "__main__":
    main()
