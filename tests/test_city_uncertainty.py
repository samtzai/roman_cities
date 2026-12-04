"""Per-city conformal radii and confidence levels."""

import numpy as np

from src.uncertainty import CityUncertainty, difficulty_features
from tests.helpers import synthetic_places


def _errors(df, seed=0):
    """Synthetic errors that grow with the manuscript disagreement."""
    rng = np.random.default_rng(seed)
    return np.abs(rng.normal(40, 15, len(df))) * (1 + 3 * df.recension_gap_deg.to_numpy())


def test_coverage_close_to_nominal_on_exchangeable_data():
    df = synthetic_places(600, seed=3)
    err = _errors(df, 1)
    train, test = df.iloc[:400], df.iloc[400:]
    u = CityUncertainty().fit(train, err[:400])
    pred = u.predict(test)
    for lv, col in ((0.8, "radius_80"), (0.9, "radius_90")):
        cov = float((err[400:] <= pred[col]).mean())
        assert abs(cov - lv) < 0.08
    assert (pred.radius_90 >= pred.radius_80).all()


def test_adaptive_radius_grows_with_difficulty_and_levels_are_ordered():
    df = synthetic_places(400, seed=4)
    err = _errors(df, 2)
    u = CityUncertainty().fit(df, err)
    assert u.beta_[0] > 0  # manuscript disagreement -> larger radius
    pred = u.predict(df)
    means = pred.groupby("confidence_level").radius_90.mean()
    assert means["alta"] < means["media"] < means["baja"]


def test_plain_conformal_has_one_radius_and_pit_in_unit_interval():
    df = synthetic_places(200, seed=5)
    err = _errors(df)
    u = CityUncertainty(adaptive=False).fit(df, err)
    pred = u.predict(df)
    assert pred.radius_90.nunique() == 1
    np.testing.assert_allclose(pred.radius_90, pred.radius_90_global)
    p = u.pit(df, err)
    assert ((p >= 0) & (p <= 1)).all()


def test_knn_feature_excludes_self_and_round_trip():
    df = synthetic_places(50)
    f_self = difficulty_features(df, df, k=3, exclude_self=True)
    f_incl = difficulty_features(df, df, k=3, exclude_self=False)
    assert (f_self[:, 1] > f_incl[:, 1]).all()
    u = CityUncertainty().fit(df, _errors(df))
    v = CityUncertainty.from_dict(u.to_dict())
    np.testing.assert_allclose(v.predict(df).radius_90, u.predict(df).radius_90)
