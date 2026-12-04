"""Out-of-fold errors and the robust z-score behind the suspects list."""

import numpy as np

from src.model import ProvinceLinear
from src.oof import oof_errors, robust_z
from tests.helpers import synthetic_places


def test_robust_z_flags_injected_outliers():
    df = synthetic_places(120, noise_deg=0.15, seed=1)
    bad = [3, 50, 77]
    df.loc[bad, "Modern_Lat"] += 3.0  # ~330 km off: a copying error
    z = robust_z(oof_errors(df, ProvinceLinear, 5, seed=0))
    assert set(bad) <= set(np.flatnonzero(z > 3.0))


def test_oof_errors_are_deterministic_and_out_of_fold():
    df = synthetic_places(60, noise_deg=0.1)
    a, b = oof_errors(df, ProvinceLinear, 5, seed=0), oof_errors(df, ProvinceLinear, 5, seed=0)
    np.testing.assert_array_equal(a, b)
    assert (a > 0).all()


def test_robust_z_of_constant_errors_is_zero():
    assert (robust_z(np.ones(10)) == 0).all()
