"""Jackknife mean map and spread from the leave-one-out replicates."""

import numpy as np
import pandas as pd

from src.jackknife import load_loo_maps, mean_map, node_spread
from src.model import LinearMap, ProvinceLinear, average_models
from src.utils.io import write_json
from tests.helpers import synthetic_places


def _loo_maps(df, make):
    return [make().fit(df.drop(index=i)).to_dict() for i in df.index]


def test_average_of_identical_maps_is_that_map():
    df = synthetic_places(60, noise_deg=0.1)
    for make in (LinearMap, lambda: ProvinceLinear(alpha=20)):
        m = make().fit(df)
        avg = average_models([m.to_dict()] * 3)
        np.testing.assert_allclose(avg.predict(df), m.predict(df))


def test_mean_of_loo_maps_is_close_to_the_full_fit_and_spread_is_positive():
    df = synthetic_places(60, noise_deg=0.3)
    maps = _loo_maps(df, LinearMap)
    full = LinearMap().fit(df)
    mean = mean_map(maps)
    assert np.abs(mean.coef_ - full.coef_).max() < 0.02
    nodes = pd.DataFrame(
        {"Ptolemy_Lon": [6.0, 12.0], "Ptolemy_Lat": [38.0, 42.0], "province": "Unknown"}
    )
    sp = node_spread(maps, nodes)
    assert sp["cov"].shape == (2, 2, 2) and (sp["se_km"] > 0).all()
    assert (np.linalg.eigvalsh(sp["cov"]) >= -1e-9).all()
    # noiseless data: every leave-one-out map is exact, so there is no spread
    exact_nodes = nodes.assign(province=["Baetica", "Lusitania"])
    exact = node_spread(
        _loo_maps(synthetic_places(60), lambda: ProvinceLinear(alpha=0.0)), exact_nodes
    )
    assert (exact["se_km"] < 1e-6).all()


def test_province_average_uses_the_replicates_that_have_the_province():
    df = synthetic_places(60, noise_deg=0.2)
    maps = _loo_maps(df, lambda: ProvinceLinear(alpha=20, min_places=19))
    # 20 places per province: every leave-one-out replicate still has >= 19, so all are fitted
    avg = average_models(maps)
    assert set(avg.coef_) == {"Baetica", "Lusitania", "Tarraconensis"}


def test_load_loo_maps_keeps_only_in_pool_folds(tmp_path):
    d = tmp_path / "loo" / "d0_98" / "linear"
    recs = [{"in_pool": i < 2, "model": {"kind": "linear", "coef": [[i]]}} for i in range(4)]
    write_json(recs, d / "maps.json")
    got = load_loo_maps(tmp_path, {"data": "d0_98", "model": "linear"})
    assert [g["coef"][0][0] for g in got] == [0, 1]
