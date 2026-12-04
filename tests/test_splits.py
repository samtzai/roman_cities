"""Shared cross-validation folds."""

import numpy as np

from src.splits import build_splits, make_splits
from tests.helpers import synthetic_places

CV = {"n_folds": 5, "n_repeats": 2, "spatial_blocks": 15}


def test_loo_holds_out_every_place_once_and_is_deterministic():
    df = synthetic_places(40)
    folds = list(make_splits(df, 5, 2, "loo", 0))
    assert len(folds) == len(df)
    assert sorted(int(te[0]) for _, _, _, te in folds) == list(range(len(df)))
    for rep, _, tr, te in folds:
        assert rep == 1 and len(te) == 1 and len(tr) == len(df) - 1 and te[0] not in tr
    again = list(make_splits(df, 5, 2, "loo", 99))  # the seed is irrelevant
    assert all(np.array_equal(a[3], b[3]) for a, b in zip(folds, again, strict=True))


def test_spatial_folds_partition_the_places_in_every_repeat():
    df = synthetic_places(100)
    seen = {1: [], 2: []}
    for rep, _, tr, te in make_splits(df, 5, 2, "spatial", 42, 15):
        assert len(np.intersect1d(tr, te)) == 0
        assert len(tr) + len(te) == len(df)
        seen[rep].extend(te.tolist())
    for rep in seen:
        assert sorted(seen[rep]) == list(range(len(df)))


def test_splits_are_reproducible_and_spatial_repeats_differ():
    df = synthetic_places(100)
    a, b = build_splits(df, CV, 42), build_splits(df, CV, 42)
    assert a == b
    assert len(a["loo"]) == len(df)
    r1 = [f["test"] for f in a["spatial"] if f["repeat"] == 1]
    r2 = [f["test"] for f in a["spatial"] if f["repeat"] == 2]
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
