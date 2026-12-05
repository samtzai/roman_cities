"""Shared leave-one-out folds."""

import numpy as np

from src.splits import build_splits, make_splits
from tests.helpers import synthetic_places


def test_loo_holds_out_every_place_once():
    df = synthetic_places(40)
    folds = list(make_splits(df))
    assert len(folds) == len(df)
    assert sorted(int(te[0]) for _, _, _, te in folds) == list(range(len(df)))
    for rep, _, tr, te in folds:
        assert rep == 1 and len(te) == 1 and len(tr) == len(df) - 1 and te[0] not in tr


def test_splits_are_deterministic():
    df = synthetic_places(50)
    a, b = build_splits(df), build_splits(df)
    assert a == b and set(a) == {"n", "cities", "loo"} and len(a["loo"]) == len(df)
    assert all(np.array_equal(f["test"], [i]) for i, f in enumerate(a["loo"]))


def test_spatial_blocks_hold_out_every_place_once():
    from src.splits import build_spatial_splits

    df = synthetic_places(60)
    a = build_spatial_splits(df, 6, seed=1)
    assert a == build_spatial_splits(df, 6, seed=1)
    tests = sorted(i for f in a["spatial"] for i in f["test"])
    assert tests == list(range(len(df))) and len(a["spatial"]) <= 6
    assert all(a["block"][i] == a["block"][f["test"][0]] for f in a["spatial"] for i in f["test"])


def test_spatial_folds_load_and_exclude_the_block(tmp_path):
    from src.splits import build_spatial_splits, load_folds
    from src.utils.io import write_json

    df = synthetic_places(60)
    write_json(build_spatial_splits(df, 5, seed=0), tmp_path / "spatial.json")
    folds = load_folds(tmp_path / "spatial.json", "spatial")
    for _, _, tr, te in folds:
        assert not set(tr) & set(te) and len(tr) + len(te) == len(df)
