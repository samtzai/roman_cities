import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from src.empire.geo import RegionGeo, RegionLand
from src.empire.prior import EmpirePrior, RegionPrior
from src.empire.projection import Laea
from tests.conftest import LAND_BOX


@pytest.fixture(scope="module")
def region_geo(geo) -> RegionGeo:
    proj = Laea(40.0, -4.0)
    return RegionGeo(proj, RegionLand(box(*LAND_BOX), proj), geo.terrain, LAND_BOX)


def test_region_land_contains_points_in_projection(region_geo):
    xy = region_geo.proj.forward(np.array([40.0, 40.0]), np.array([-3.0, 1.0]))
    assert region_geo.land.contains_km(xy).tolist() == [True, False]


def test_random_land_points_are_on_land(region_geo):
    lat, lon = region_geo.random_land_points(200, seed=1)
    assert len(lat) == 200
    assert (lon > LAND_BOX[0]).all() and (lon < LAND_BOX[2]).all()


def test_prior_moves_sea_predictions_onto_land(region_geo):
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(38.5, 41.5, 60), rng.uniform(-3.5, -2.5, 60)  # plain, east of -4
    prior = RegionPrior(region_geo, lam=0.0, radius_km=75, step_km=10, n_land=500)
    prior.fit(lat, lon, lat + 0.1, lon)
    assert prior.sigma_km > 5
    la, lo = prior.apply(np.array([40.0]), np.array([-1.9]))  # just in the sea
    assert region_geo.land.contains_km(region_geo.proj.forward(la, lo)).all()


def test_empire_prior_skips_regions_with_few_training_places(region_geo):
    class Stub:
        def region(self, *_):
            return region_geo

    regions = pd.DataFrame({"region_id": ["R1"]})
    prior = EmpirePrior(
        Stub(), regions, min_places=15, lam=0.0, radius_km=30, step_km=10, n_land=200
    )
    train = pd.DataFrame(
        {"region_id": ["R1"] * 5, "Modern_Lat": [40.0] * 5, "Modern_Lon": [-3.0] * 5}
    )
    test = train.iloc[:2]
    pred = np.array([[40.1, -3.0], [40.2, -3.1]])
    out = prior.apply(train, np.tile([40.0, -3.0], (5, 1)), test, pred)
    np.testing.assert_allclose(out, pred)  # 5 < 15 training places: unchanged
