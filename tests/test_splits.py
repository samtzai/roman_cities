"""Shared cross-validation folds."""

import numpy as np

from src.splits import build_splits, make_splits
from tests.helpers import synthetic_places

CV = {"n_folds": 5, "n_repeats": 2, "spatial_blocks": 15}


def test_folds_partition_the_places():
    df = synthetic_places(100)
    for split in ("random", "spatial"):
        seen = {1: [], 2: []}
        for rep, _, tr, te in make_splits(df, 5, 2, split, 42, 15):
            assert len(np.intersect1d(tr, te)) == 0
            assert len(tr) + len(te) == len(df)
            seen[rep].extend(te.tolist())
        for rep in seen:
            assert sorted(seen[rep]) == list(range(len(df)))


def test_splits_are_reproducible_and_repeats_differ():
    df = synthetic_places(100)
    a, b = build_splits(df, CV, 42), build_splits(df, CV, 42)
    assert a == b
    r1 = [f["test"] for f in a["random"] if f["repeat"] == 1]
    r2 = [f["test"] for f in a["random"] if f["repeat"] == 2]
    assert r1 != r2


def test_spatial_blocks_are_never_split():
    from sklearn.cluster import KMeans

    df = synthetic_places(100)
    blocks = KMeans(n_clusters=15, n_init=10, random_state=42).fit_predict(
        df[["Modern_Lat", "Modern_Lon"]].to_numpy()
    )
    for rep, _, _, te in make_splits(df, 5, 1, "spatial", 42, 15):
        assert rep == 1
        in_test = set(blocks[te])
        out_test = set(np.delete(blocks, te))
        assert not in_test & out_test
