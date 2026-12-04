"""Confident-learning cleaners (training fold only)."""

import numpy as np
import pytest

from src.cleaning import (
    CleanlabCleaner,
    RobustResidualCleaner,
    build_cleaner,
    oof_errors,
    robust_z,
)
from src.model import LinearMap, ProvinceLinear
from tests.helpers import synthetic_places


def _with_outliers(n=120, bad=(3, 50, 77)):
    df = synthetic_places(n, noise_deg=0.15, seed=1)
    df.loc[list(bad), "Modern_Lat"] += 3.0  # ~330 km off: a copying error
    return df, np.array(bad)


def test_robust_z_flags_injected_outliers():
    df, bad = _with_outliers()
    err = oof_errors(df, ProvinceLinear, 5, seed=0)
    res = RobustResidualCleaner(tau=3.0).fit_apply(df, err)
    assert set(bad) <= set(np.flatnonzero(res.flagged))
    assert (res.weights[bad] == 0).all()
    assert res.n_flagged <= 0.1 * len(df)


def test_downweight_keeps_rows_with_huber_weights():
    df, bad = _with_outliers()
    err = oof_errors(df, ProvinceLinear, 5, seed=0)
    res = RobustResidualCleaner(tau=3.0, action="downweight").fit_apply(df, err)
    assert ((res.weights[bad] > 0) & (res.weights[bad] < 1)).all()
    np.testing.assert_allclose(res.weights[res.flagged], 3.0 / res.score[res.flagged])


def test_cap_on_removed_fraction_and_infinite_tau():
    err = np.r_[np.full(80, 10.0) + np.arange(80) * 0.01, np.full(20, 500.0)]
    df = synthetic_places(100)
    res = RobustResidualCleaner(tau=3.0, max_remove_frac=0.05).fit_apply(df, err)
    assert res.n_flagged == 5
    assert RobustResidualCleaner(tau=np.inf).fit_apply(df, err).n_flagged == 0
    assert np.isfinite(robust_z(np.ones(10))).all()


def test_cleaner_only_sees_the_rows_it_is_given():
    df, _ = _with_outliers()
    train = df.iloc[:90]
    res = RobustResidualCleaner().fit_apply(train, oof_errors(train, LinearMap, 5, 0))
    assert len(res.weights) == len(train)


def test_cleanlab_cleaner_finds_outliers():
    pytest.importorskip("cleanlab")
    df, bad = _with_outliers()
    res = CleanlabCleaner(max_remove_frac=0.1).fit_apply(df, np.zeros(len(df)))
    assert len(set(bad) & set(np.flatnonzero(res.flagged))) >= 2


def test_factory():
    assert build_cleaner({"method": "none"}).method == "none"
    assert build_cleaner({"method": "robust_z", "tau": 2.5}).tau == 2.5
    with pytest.raises(ValueError):
        build_cleaner({"method": "iqr"})
