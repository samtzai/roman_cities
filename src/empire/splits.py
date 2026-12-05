"""
Stage ``empire_splits``: leave-one-site-out folds (the empire-wide leave-one-out).

A place that Ptolemy lists twice at the same modern site (``site_id``) would leak its location
to its twin, so all entries of a site are held out together. For sites with a single entry this
is the plain leave-one-out of ``src/splits.py`` (same JSON layout, read with
``src.splits.load_folds``). Deterministic, no seed.

    python3 -m src.empire.splits --data outputs/empire/data/places.csv \\
        --output-dir outputs/empire/splits
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils.io import write_json


def build_splits(df: pd.DataFrame) -> dict:
    """Folds as a JSON-friendly dict: one fold per modern site, in order of first appearance."""
    folds = []
    for i, (_, g) in enumerate(df.groupby("site_id", sort=False), start=1):
        folds.append({"repeat": 1, "fold": i, "test": [int(j) for j in g.index]})
    return {"n": len(df), "cities": df.City.tolist(), "loo": folds}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/empire/data/places.csv")
    parser.add_argument("--output-dir", default="outputs/empire/splits")
    args = parser.parse_args(argv)
    splits = build_splits(pd.read_csv(args.data))
    write_json(splits, Path(args.output_dir) / "splits.json")
    print(f"{len(splits['loo'])} leave-one-site-out folds for {splits['n']} places")


if __name__ == "__main__":
    main()
