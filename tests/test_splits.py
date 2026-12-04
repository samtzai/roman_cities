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
