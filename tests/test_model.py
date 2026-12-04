"""Global and per-province affine maps."""

import numpy as np
import pytest

from src.model import LinearMap, ProvinceLinear, build_model, model_from_dict
from tests.helpers import MAPS, synthetic_places


def test_province_maps_are_recovered_exactly():
    df = synthetic_places(90)
    m = ProvinceLinear(alpha=0.0).fit(df)
    for p, coef in MAPS.items():
        np.testing.assert_allclose(m.coef_[p], coef, atol=1e-8)
    np.testing.assert_allclose(m.predict(df), df[["Modern_Lat", "Modern_Lon"]], atol=1e-8)


def test_strong_pooling_gives_global_slopes():
    df = synthetic_places(90)
    m = ProvinceLinear(alpha=1e9).fit(df)
    for coef in m.coef_.values():
        np.testing.assert_allclose(coef[1:], m.global_[1:], atol=1e-5)


def test_linear_map_equals_the_global_map_of_province_model():
    df = synthetic_places(90, noise_deg=0.2)
    np.testing.assert_allclose(LinearMap().fit(df).coef_, ProvinceLinear().fit(df).global_)


def test_unknown_or_small_province_uses_global_map():
    df = synthetic_places(90)
    m = ProvinceLinear(min_places=40).fit(df)
    assert m.coef_ == {}
    test = df.head(5).assign(province="Unknown")
    np.testing.assert_allclose(m.predict(test), test.pipe(LinearMap().fit(df).predict))


def test_zero_weight_equals_dropping_the_row():
    df = synthetic_places(90, noise_deg=0.3)
    w = np.ones(len(df))
    w[:7] = 0
    for model in (LinearMap(), ProvinceLinear(alpha=20)):
        a = model.fit(df, sample_weight=w).predict(df)
        b = type(model)(**({} if isinstance(model, LinearMap) else {"alpha": 20}))
        np.testing.assert_allclose(a, b.fit(df.iloc[7:]).predict(df), atol=1e-9)


def test_serialisation_round_trip_and_factory():
    df = synthetic_places(60, noise_deg=0.1)
    for spec in ({"kind": "linear"}, {"kind": "province_linear", "alpha": 20.0}):
        m = build_model(spec).fit(df)
        np.testing.assert_allclose(model_from_dict(m.to_dict()).predict(df), m.predict(df))
    with pytest.raises(ValueError):
        build_model({"kind": "xgboost"})
