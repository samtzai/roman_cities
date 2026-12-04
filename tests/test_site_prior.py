import numpy as np
import pytest

from src.site_prior import (
    CoastCorrection,
    Land,
    SitePrior,
    SitePriorDataMissing,
    Terrain,
    from_km,
    make_post,
    status,
    to_km,
)


def test_missing_cache_raises_clear_error(tmp_path):
    with pytest.raises(SitePriorDataMissing, match="site_prior download"):
        Land.from_cache(str(tmp_path))
    with pytest.raises(SitePriorDataMissing, match="site_prior download"):
        Terrain.from_cache(str(tmp_path))
    assert "missing" in status(str(tmp_path))


def test_projection_round_trip():
    lat, lon = np.array([40.4, 37.2]), np.array([-3.7, -6.9])
    la, lo = from_km(to_km(lat, lon))
    np.testing.assert_allclose(la, lat, atol=1e-9)
    np.testing.assert_allclose(lo, lon, atol=1e-9)


def test_make_post_none_is_identity(geo):
    assert make_post("none", geo) is None
    with pytest.raises(ValueError):
        make_post("bogus", geo)


def test_coast_correction_moves_sea_points_inland(geo):
    lat, lon = np.array([40.0, 40.0]), np.array([-1.5, -3.0])  # sea (east of -2), land
    la, lo = CoastCorrection(geo, inland_km=5).apply(lat, lon)
    xy = to_km(la, lo)
    assert geo.land.contains_km(xy).all()
    assert lo[1] == pytest.approx(-3.0)  # land point untouched
    assert -2.2 < lo[0] < -2.0  # ~5 km inside the coast


def _calibrated_prior(geo, lam):
    rng = np.random.default_rng(1)
    # training cities all lie on the flat plain east of -4 deg
    true_lat, true_lon = rng.uniform(38.5, 41.5, 40), rng.uniform(-3.8, -2.3, 40)
    xy = to_km(true_lat, true_lon) + rng.normal(0, 25, (40, 2))
    return SitePrior(geo, lam=lam, n_land=2000).fit(true_lat, true_lon, *from_km(xy))


def test_prior_without_terrain_keeps_interior_points(geo):
    prior = _calibrated_prior(geo, lam=0.0)
    la, lo = prior.apply(np.array([40.0]), np.array([-4.0]))  # far from the coast
    moved = np.hypot(*(to_km(la, lo) - to_km([40.0], [-4.0]))[0])
    assert moved < 1.0


def test_prior_pulls_predictions_towards_city_like_terrain(geo):
    prior = _calibrated_prior(geo, lam=1.0)
    la, lo = prior.apply(np.array([40.0]), np.array([-4.2]))  # in the mountains, near plain
    assert lo[0] > -4.2 + 0.05  # moved east, towards the plain
    assert geo.land.contains_km(to_km(la, lo)).all()


def test_prior_requires_fit(geo):
    with pytest.raises(RuntimeError):
        SitePrior(geo, n_land=500).apply(np.array([40.0]), np.array([-3.0]))
