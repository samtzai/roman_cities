"""Unit tests of the Hispania paper modules (src/paper/), on synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model import LinearMap
from src.paper.core import (
    PolyMap,
    conformal_quantile,
    ellipse_axes,
    gaussian_coverage,
    n_terms,
    poly_terms,
    residuals_en,
)
from src.paper.data import PaperSetError, select_paper_places
from src.paper.site_probability import site_probability


def synthetic(n=120, seed=0, noise=(0.4, 0.3), hetero=False, quad=0.0):
    rng = np.random.default_rng(seed)
    plon, plat = rng.uniform(3, 18, n), rng.uniform(36, 45, n)
    x, y = plon - 10, plat - 40
    s = (0.2 + 0.25 * (x + 7)) if hetero else 1.0
    lat = 39.4 + 0.1 * x + 0.8 * y + quad * y**2 + rng.normal(0, noise[1], n) * s
    lon = -4.2 + 0.84 * x - 0.36 * y + rng.normal(0, noise[0], n) * s
    return pd.DataFrame(
        {
            "City": [f"C{i}" for i in range(n)],
            "catalogue_id": [f"{i:04d}" for i in range(n)],
            "province": rng.choice(["Baetica", "Lusitania", "Tarraconensis"], n),
            "Ptolemy_Lon": plon,
            "Ptolemy_Lat": plat,
            "Modern_Lon": lon,
            "Modern_Lat": lat,
        }
    )


def test_poly_terms_counts():
    for d in (1, 2, 3):
        assert poly_terms(np.r_[1.0, 2.0], np.r_[40.0, 41.0], d).shape == (2, n_terms(d))


def test_polymap_order1_equals_linear_map():
    df = synthetic()
    a = PolyMap(1).fit(df).predict(df)
    b = LinearMap().fit(df).predict(df)
    np.testing.assert_allclose(a, b, atol=1e-8)


def test_paper_set_guard():
    places = synthetic(10).assign(is_original98=[True] * 8 + [False] * 2, recension_gap_deg=0.0)
    assert len(select_paper_places(places, {"subset": "original"}, 8)) == 8
    with pytest.raises(PaperSetError):
        select_paper_places(places, {"subset": "original"}, 98)
    with pytest.raises(PaperSetError):
        select_paper_places(places, {"subset": "all"}, 8)


def test_site_probability_formula():
    s = np.diag([60.0**2, 45.0**2])
    lat0, lon0 = 40.0, -4.0
    dlon_1s = 60.0 / (111.32 * np.cos(np.radians(lat0)))
    dlat_3s = 3 * 45.0 / 110.57
    r = site_probability(
        lat0, lon0, [lat0, lat0, lat0 + dlat_3s], [lon0, lon0 + dlon_1s, lon0], s, q90=2.2
    )
    np.testing.assert_allclose(r["P"], [1.0, np.exp(-0.5), np.exp(-4.5)], rtol=2e-3)
    np.testing.assert_allclose(r["P"][1], 0.607, atol=1e-3)
    np.testing.assert_allclose(r["P"][2], 0.011, atol=1e-3)
    assert list(r["inside_90"]) == [True, True, False]


def test_gaussian_coverage_and_conformal_quantile():
    assert gaussian_coverage(1.0) == pytest.approx(0.3935, abs=1e-4)
    s = np.arange(1, 100, dtype=float)  # 99 scores: ceil(100 * 0.9) = 90th smallest
    assert conformal_quantile(s, 0.9) == 90.0
    a, b, az = ellipse_axes(np.diag([4.0, 1.0]))
    assert (a, b) == pytest.approx((2.0, 1.0)) and az == pytest.approx(90.0)


def test_conformal_region_covers_on_normal_data():
    from src.paper.regions import coverage_table, nested_scores

    df = synthetic(80, seed=3)
    sc = nested_scores(
        df, 1, [np.array([i]) for i in range(len(df))], {"k_local": 20, "kappa": 10.0}
    )
    tab = coverage_table(sc, [0.9], "loo").set_index("region")
    assert tab.loc["conformal_global", "observed"] >= 0.8
    assert 0.8 <= tab.loc["gaussian", "observed"] <= 1.0


def test_one_sigma_coverage_on_normal_data():
    from src.paper.ellipses_cov import loo_distances

    df = synthetic(200, seed=5)
    d = loo_distances(df, 1, {"province_kappa": 10.0, "k_local": 25, "kappa": 10.0})
    assert abs((d.d_global <= 1).mean() - gaussian_coverage(1)) < 0.1


def test_assumptions_detect_violations():
    from src.paper.assumptions import run_assumptions

    cfg = {"reset_powers": [2, 3], "orders": ["catalogue", "lon"], "ljungbox_lags": [1, 5]}
    clean, _, _ = run_assumptions(synthetic(200, seed=1), cfg, 0.05)
    het, _, _ = run_assumptions(synthetic(200, seed=1, hetero=True), cfg, 0.05)
    curv, _, _ = run_assumptions(synthetic(200, seed=1, quad=0.05), cfg, 0.05)
    bp = lambda t: t[(t.test == "Breusch-Pagan") & (t.coord == "lat")].p.iloc[0]  # noqa: E731
    reset = lambda t: t[(t.test == "RESET (power 2)") & (t.coord == "lat")].p.iloc[0]  # noqa: E731
    assert bp(het) < 0.01 < bp(clean)
    assert reset(curv) < 0.01 < reset(clean)


def test_residuals_en_units():
    df = pd.DataFrame({"Modern_Lat": [40.0], "Modern_Lon": [-3.0]})
    r = residuals_en(df, np.array([[39.0, -4.0]]))
    assert r[0, 1] == pytest.approx(110.57)
    assert r[0, 0] == pytest.approx(111.32 * np.cos(np.radians(40.0)))


def test_compare_methods_families():
    from src.paper.compare_methods import N_PARAMS, fit_predict

    df = synthetic(n=80, seed=3, noise=(1e-6, 1e-6))
    cfg = {"helmert_aspect_lat": 40.0}
    tr, te = df.iloc[:60], df.iloc[60:]
    truth = te[["Modern_Lat", "Modern_Lon"]].to_numpy()
    # noise-free affine data: the affine map is exact, the simpler families are not
    np.testing.assert_allclose(fit_predict("affine", tr, te, cfg), truth, atol=1e-4)
    for m in ("shift", "lon_stretch", "scale_shift", "scale_shift_province", "helmert"):
        assert np.abs(fit_predict(m, tr, te, cfg) - truth).max() > 0.01, m
    assert N_PARAMS["affine"] == 6 and N_PARAMS["helmert"] == 4


def test_helmert_recovers_a_similarity():
    from src.paper.compare_methods import fit_predict

    rng = np.random.default_rng(1)
    c = np.cos(np.radians(40.0))
    plon, plat = rng.uniform(3, 18, 50), rng.uniform(36, 45, 50)
    u, v = (plon - 10) * c, plat - 40
    a, b = 0.8 * np.cos(0.2), 0.8 * np.sin(0.2)
    lon = (1.0 + a * u - b * v) / c
    lat = 39.0 + b * u + a * v
    df = pd.DataFrame({"Ptolemy_Lon": plon, "Ptolemy_Lat": plat, "Modern_Lon": lon,
                       "Modern_Lat": lat, "province": "X"})  # fmt: skip
    p = fit_predict("helmert", df, df, {"helmert_aspect_lat": 40.0})
    np.testing.assert_allclose(p, df[["Modern_Lat", "Modern_Lon"]].to_numpy(), atol=1e-9)


def test_outliers_flags_a_planted_copying_error():
    from src.paper.outliers import run_outliers

    df = synthetic(n=90, seed=5, noise=(0.2, 0.15))
    df.loc[7, "Ptolemy_Lat"] += 2.5  # a 'copying error' in one entry
    cat = pd.DataFrame({"catalogue_id": df.catalogue_id, "name": df.City, "chapter": "2.06",
                        "Ptolemy_Lon": df.Ptolemy_Lon, "Ptolemy_Lat": df.Ptolemy_Lat,
                        "Ptolemy_Lon_Xi": df.Ptolemy_Lon, "Ptolemy_Lat_Xi": df.Ptolemy_Lat,
                        "Ptolemy_Lon_Omega": df.Ptolemy_Lon,
                        "Ptolemy_Lat_Omega": df.Ptolemy_Lat - 2.5 * (df.index == 7)})  # fmt: skip
    zcfg = {"k_local": 25, "kappa": 10.0, "conformal_level": 0.9}
    m, t = run_outliers(df, cat, {"k_neighbours": 8, "name_similarity": 0.95}, zcfg)
    row = t.set_index("City").loc["C7"]
    assert not row.inside_90 and row.nb_deviation_rank == 1
    assert row.omega_inside_90  # the other 'recension' repairs it
    assert "C7" in m["outside_90"]
