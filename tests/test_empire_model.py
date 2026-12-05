import numpy as np
import pytest

from src.empire.model import EmpireAffine, average_models, build_model
from src.empire.projection import Laea, region_centres
from src.metrics import haversine_km
from tests.helpers_empire import CENTRES, MODELS, synthetic_empire


def _mae(model, df) -> float:
    p = model.predict(df)
    return float(haversine_km(df.Modern_Lat, df.Modern_Lon, p[:, 0], p[:, 1]).mean())


def test_laea_round_trip_and_local_scale():
    proj = Laea(45.0, 10.0)
    lat, lon = np.array([45.0, 47.5, 38.2]), np.array([10.0, 14.0, 5.5])
    la, lo = proj.inverse(proj.forward(lat, lon))
    np.testing.assert_allclose(la, lat, atol=1e-9)
    np.testing.assert_allclose(lo, lon, atol=1e-9)
    xy = proj.forward(np.array([45.0, 45.5]), np.array([10.0, 10.0]))
    d = haversine_km(45.0, 10.0, 45.5, 10.0)
    assert np.hypot(*(xy[1] - xy[0])) == pytest.approx(float(d), rel=1e-3)


def test_region_centres_are_rounded():
    df = synthetic_empire()
    c = region_centres(df)
    assert set(c) == {"R1", "R2"}
    assert all(float(v) == round(float(v)) for pair in c.values() for v in pair)


def test_global_is_exact_for_a_single_affine_map():
    df = synthetic_empire()
    r1 = df[df.region_id == "R1"]
    # one map per province in R1 differ, so use one province only: exact for a single affine
    one = r1[r1.province == "A"]
    m = build_model(MODELS["global"], CENTRES).fit(one)
    assert _mae(m, one) < 60  # the empire map is in lon/lat, the truth in LAEA: near-exact


def test_hierarchy_beats_global_when_provinces_differ():
    df = synthetic_empire(noise_deg=0.02)
    tr, te = df.iloc[:120], df.iloc[120:]
    maes = {k: _mae(build_model(s, CENTRES).fit(tr), te) for k, s in MODELS.items()}
    assert maes["region"] < maes["global"]
    assert maes["province_pooled"] < maes["region"]
    assert maes["province_pooled"] < 15  # km, near the noise floor


def test_small_regions_and_provinces_fall_back_to_the_parent():
    df = synthetic_empire(n=60)
    spec = dict(MODELS["province_pooled"], min_region=1000)
    m = build_model(spec, CENTRES).fit(df)
    assert m.regions_ == {} and m.provinces_ == {}
    spec = dict(MODELS["province_pooled"], min_province=1000)
    m = build_model(spec, CENTRES).fit(df)
    assert set(m.regions_) == {"R1", "R2"} and m.provinces_ == {}


def test_unknown_region_uses_the_empire_map():
    df = synthetic_empire()
    m = build_model(MODELS["province_pooled"], CENTRES).fit(df)
    other = df.iloc[:5].assign(region_id="ZZ", province="zz")
    g = build_model(MODELS["global"], CENTRES).fit(df)
    np.testing.assert_allclose(m.predict(other), g.predict(other))


def test_levels_are_validated():
    with pytest.raises(ValueError):
        EmpireAffine(CENTRES, ("province",))
    with pytest.raises(ValueError):
        EmpireAffine(CENTRES, ("continent",))


def test_serialisation_and_average():
    df = synthetic_empire(noise_deg=0.02)
    m = build_model(MODELS["province_pooled"], CENTRES).fit(df)
    m2 = EmpireAffine.from_dict(m.to_dict())
    np.testing.assert_allclose(m.predict(df), m2.predict(df))
    folds = [build_model(MODELS["province_pooled"], CENTRES).fit(df.drop(index=i)) for i in (0, 1)]
    avg = average_models([f.to_dict() for f in folds])
    np.testing.assert_allclose(avg.global_, np.mean([f.global_ for f in folds], axis=0), atol=1e-12)
    assert set(avg.provinces_) == set(m.provinces_)
    with pytest.raises(ValueError):
        average_models([])
