"""
Stage ``paper_splits``: the folds of the paper, rebuilt on the 98 cities only.

* ``loo``      - leave-one-out (the headline evaluation);
* ``kfold``    - ``k``-fold repeated ``repeats`` times (shuffle seeds ``0 .. repeats-1``);
* ``spatial``  - k-means blocks of the real sites (ETRS89/UTM 30N km), ``n_blocks`` blocks and the
  sensitivity sizes; every block is held out once (extrapolation into an empty area).

    python3 -m src.paper.splits --data outputs/paper/data/places98.csv \\
        --output-dir outputs/paper/splits
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.splits import spatial_blocks
from src.utils.io import read_json, write_json
from src.utils.params import load_params


def build_paper_splits(df: pd.DataFrame, cfg: dict, seed: int) -> dict:
    n = len(df)
    from sklearn.model_selection import KFold

    kf = cfg["kfold"]
    kfold = []
    for rep in range(int(kf["repeats"])):
        f = KFold(int(kf["k"]), shuffle=True, random_state=rep)
        kfold.append([te.tolist() for _, te in f.split(np.arange(n))])
    spatial = {}
    for nb in [cfg["spatial"]["n_blocks"], *cfg["spatial"].get("sensitivity", [])]:
        lab = spatial_blocks(df, int(nb), seed)
        spatial[str(nb)] = lab.tolist()
    return {
        "n": n,
        "cities": df.City.tolist(),
        "loo": [[i] for i in range(n)],
        "kfold": kfold,
        "spatial": spatial,
        "n_blocks": int(cfg["spatial"]["n_blocks"]),
    }


def folds_of(splits: dict, kind: str, n_blocks: int | None = None) -> list[list[np.ndarray]]:
    """Fold lists (one list per repeat) of ``loo``, ``kfold`` or ``spatial``."""
    if kind == "loo":
        return [[np.asarray(t) for t in splits["loo"]]]
    if kind == "kfold":
        return [[np.asarray(t) for t in rep] for rep in splits["kfold"]]
    if kind == "spatial":
        lab = np.asarray(splits["spatial"][str(n_blocks or splits["n_blocks"])])
        return [[np.flatnonzero(lab == b) for b in np.unique(lab)]]
    raise ValueError(kind)


def load_splits(path: str | Path) -> dict:
    return read_json(path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--output-dir", default="outputs/paper/splits")
    args = ap.parse_args(argv)
    p = load_params()
    df = pd.read_csv(args.data)
    sp = build_paper_splits(df, p["paper"]["splits"], p["random_seed"])
    write_json(sp, Path(args.output_dir) / "splits.json")
    print(f"paper splits: loo {sp['n']}, kfold {len(sp['kfold'])} x, spatial {list(sp['spatial'])}")


if __name__ == "__main__":
    main()
