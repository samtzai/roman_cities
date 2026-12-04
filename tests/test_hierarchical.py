"""Tests for the hierarchical Bayesian model (short NUTS runs on synthetic data)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("numpyro")

from src.experiments import run_experiment  # noqa: E402
from src.hierarchical import (  # noqa: E402
    PTOL_CENTER,
    SOURCES,
    HierarchicalBayes,
    _np_logsumexp,
    _pattern_loglik,
    build_observations,
)
from src.site_prior import from_km, to_km  # noqa: E402

PROVS = ("Baetica", "Lusitania", "Tarraconensis")


@pytest.fixture(scope="module")
def places() -> pd.DataFrame:
    """Two recensions of a linear map + 20 km noise; three Xi values carry a 2° copying error."""
    rng = np.random.default_rng(3)
    n = 70
    lat, lon = rng.uniform(37, 43, n), rng.uniform(-8, 2, n)
    xy = to_km(lat, lon)
    xy = xy + rng.normal(0, 20, xy.shape)
    lat_n, lon_n = from_km(xy)
    p_lon, p_lat = lon + 14.0, (lat - 40) * 1.25 + 40.5
    df = pd.DataFrame(
        {
            "City": [f"syn_{i}" for i in range(n)],
            "Ptolemy_Lon": p_lon,
            "Ptolemy_Lat": p_lat,
            "Modern_Lat": lat_n,
            "Modern_Lon": lon_n,
            "province": np.array(PROVS)[(lon > -4).astype(int) + (lat > 40).astype(int)],
            "Ptolemy_Lon_Omega": np.round(p_lon * 12) / 12,
            "Ptolemy_Lat_Omega": np.round(p_lat * 12) / 12,
            "Ptolemy_Lon_Xi": np.round(p_lon * 12) / 12,
            "Ptolemy_Lat_Xi": np.round(p_lat * 12) / 12,
        }
    )
    df.loc[[5, 17, 33], "Ptolemy_Lat_Xi"] += 2.0
    return df


@pytest.fixture(scope="module")
def fitted(places):
    return HierarchicalBayes(num_warmup=200, num_samples=200, seed=1).fit(places)


def test_build_observations_uses_recensions_and_provinces(places):
    o = build_observations(places)
    assert o.mask[:, SOURCES.index("omega")].all() and o.mask[:, SOURCES.index("xi")].all()
    assert not o.mask[:, SOURCES.index("given")].any()
    assert set(o.provinces) <= set(PROVS)
    single = places[["City", "Ptolemy_Lon", "Ptolemy_Lat", "Modern_Lat", "Modern_Lon"]]
    o1 = build_observations(single.assign(City=[f"x{i}" for i in range(len(single))]))
    assert o1.mask[:, SOURCES.index("given")].all() and o1.provinces == ("Unknown",)


def test_pattern_likelihood_matches_numeric_integral():
    """The closed-form latent integral equals brute-force integration over z."""
    obs = np.array([[[0.3, -0.2], [0.5, 0.1]]])
    mask = np.ones((1, 2), bool)
    combos = np.array([[0.0, 0.0]])
    a_map, b = np.array([[[0.8, -0.3], [0.1, 0.9]]]), np.array([[0.2, 0.1]])
    y, sy, sig = np.array([[0.6, 0.0]]), 0.5, np.array([0.3, 0.4])
    ll, _, _ = _pattern_loglik(
        np, obs, mask, combos, sig, np.array([1e-12, 1e-12]), 1.0, a_map, b, sy, y, np.ones(1, bool)
    )
    g = np.linspace(-4, 4, 801)
    zx, zy = np.meshgrid(g, g)
    z = np.stack([zx, zy], -1)

    def npdf(x, m, v):
        return np.exp(-((x - m) ** 2).sum(-1) / (2 * v)) / (2 * np.pi * v)

    dens = npdf(z, obs[0, 0], sig[0] ** 2) * npdf(z, obs[0, 1], sig[1] ** 2)
    dens = dens * npdf(z @ a_map[0].T + b[0], y[0], sy**2)
    num = np.log(dens.sum() * (g[1] - g[0]) ** 2)
    assert float(_np_logsumexp(ll)[0]) == pytest.approx(num, abs=1e-3)


def test_fit_predict_and_copy_errors(places, fitted):
    pred = fitted.predict(places)
    err = np.linalg.norm(
        to_km(pred.pred_lat, pred.pred_lon) - to_km(places.Modern_Lat, places.Modern_Lon), axis=1
    )
    assert np.median(err) < 45  # noise is 20 km per axis
    assert (pred.cr90_km >= pred.cr80_km).all() and ((err <= pred.cr90_km).mean() > 0.6)
    copy = fitted.copy_error_table(places)
    xi = copy[copy.source == "xi"].set_index("city").p_copy_error
    assert xi[["syn_5", "syn_17", "syn_33"]].min() > 0.9
    assert xi.drop(["syn_5", "syn_17", "syn_33"]).median() < 0.1
    prov = fitted.province_table()
    a = prov[(prov.province == "global") & (prov.param == "A_north_per_lat")]["mean"].item()
    assert a == pytest.approx(111.2 / 1.25, rel=0.15)
    assert set(fitted.noise_table().source) == {"omega", "xi"}
    assert PTOL_CENTER.shape == (2,)


def test_runner_integration_with_credible_columns(places):
    out = run_experiment(
        datasets={"syn": places},
        models=["hbayes"],
        n_folds=2,
        output_dir=None,
        verbose=False,
        hb_samples=80,
    )
    s = out["summary"].set_index("model")
    assert {"cr90_km", "ccov90"} <= set(s.columns)
    assert np.isfinite(s.loc["Hierarchical Bayes", "ccov90"])
    assert s.loc["Hierarchical Bayes", "mae_km"] < 3 * s.loc["1st Degree Polynomial", "mae_km"]
