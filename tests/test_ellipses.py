"""Conformal ellipses: geometry, leave-one-out covariances, coverage, and the report."""

import numpy as np
import pandas as pd
import pytest

from src.ellipse_report import anisotropy, circle_vs_ellipse, decide
from src.ellipses import (
    EllipseUncertainty,
    ellipse_area,
    ellipse_axes,
    mahalanobis_sq,
    offset_to_latlon,
    outer,
    plane_km,
    residual_km,
)
from src.metrics import haversine_km
from src.run_ellipses import Cell, _run_fold
from tests.helpers import MODELS, UNC, synthetic_places

PROV = np.array(["A", "B", "C"])


def _cloud(n=400, sx=60.0, sy=30.0, angle=0.0, seed=0):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 2)) * [sx, sy]
    c, s = np.cos(angle), np.sin(angle)
    return z @ np.array([[c, s], [-s, c]])  # rotated counter-clockwise by ``angle``


def test_diagonal_sigma_gives_the_expected_axes_and_area():
    sigma = np.array([[400.0, 0.0, 100.0]])  # sd 20 km east, 10 km north
    major, minor, az = ellipse_axes(sigma, t=2.0)
    assert major[0] == pytest.approx(40.0) and minor[0] == pytest.approx(20.0)
    assert az[0] == pytest.approx(90.0)  # major axis points east
    assert ellipse_area(sigma, 2.0)[0] == pytest.approx(np.pi * 40 * 20)
    # tall version: the major axis points north
    _, _, az_n = ellipse_axes(np.array([[100.0, 0.0, 400.0]]))
    assert az_n[0] == pytest.approx(0.0)


def test_mahalanobis_of_axis_points_is_one():
    sigma = np.array([[400.0, 0.0, 100.0]])
    pts = np.array([[20.0, 0.0], [0.0, 10.0]])
    np.testing.assert_allclose(mahalanobis_sq(pts, np.tile(sigma, (2, 1))), [1.0, 1.0])
    # a rotated matrix: same axes, tilted 45 degrees
    rot = np.array([[250.0, 150.0, 250.0]])
    major, minor, az = ellipse_axes(rot)
    assert (major[0], minor[0]) == pytest.approx((20.0, 10.0))
    assert az[0] == pytest.approx(45.0)
    p = np.array([[major[0] * np.sin(np.radians(az[0])), major[0] * np.cos(np.radians(az[0]))]])
    assert mahalanobis_sq(p, rot)[0] == pytest.approx(1.0)


def test_residual_frame_roundtrip_and_distance():
    rng = np.random.default_rng(1)
    plat, plon = rng.uniform(36, 43, 20), rng.uniform(-9, 3, 20)
    tlat, tlon = plat + rng.normal(0, 0.5, 20), plon + rng.normal(0, 0.5, 20)
    r = residual_km(tlat, tlon, plat, plon)
    back_lat, back_lon = offset_to_latlon(plat, plon, r[:, 0], r[:, 1])
    np.testing.assert_allclose(back_lat, tlat, atol=1e-9)
    np.testing.assert_allclose(back_lon, tlon, atol=1e-9)
    np.testing.assert_allclose(
        np.hypot(r[:, 0], r[:, 1]), haversine_km(tlat, tlon, plat, plon), rtol=0.01
    )


def test_calibration_sigma_leaves_the_place_out():
    res = _cloud(60, seed=2)
    prov = PROV[np.arange(60) % 3]
    pos = plane_km(np.linspace(37, 42, 60), np.linspace(-8, 0, 60))
    for variant in ("global", "province", "local"):
        eu = EllipseUncertainty(variant, kappa=10.0, k_local=8).fit(pos, prov, res)
        sig = eu._sigma_loo()
        for j in (0, 17, 59):
            rest = np.delete(np.arange(60), j)
            glob = outer(res[rest]).mean(axis=0)
            if variant == "global":
                want = glob
            elif variant == "province":
                g = rest[prov[rest] == prov[j]]
                want = (len(g) * outer(res[g]).mean(axis=0) + 10 * glob) / (len(g) + 10)
            else:
                d = np.hypot(*(pos[rest] - pos[j]).T)
                nn = rest[np.argsort(d)[:8]]
                want = (8 * outer(res[nn]).mean(axis=0) + 10 * glob) / (8 + 10)
            np.testing.assert_allclose(sig[j], want, rtol=1e-9)


def test_shrinkage_limits():
    res = _cloud(90, seed=3)
    prov = PROV[np.arange(90) % 3]
    pos = plane_km(np.full(90, 40.0), np.linspace(-8, 0, 90))
    far = EllipseUncertainty("province", kappa=1e9).fit(pos, prov, res).sigma(pos[:3], prov[:3])
    np.testing.assert_allclose(far, np.tile(outer(res).mean(axis=0), (3, 1)), rtol=1e-6)
    near = EllipseUncertainty("province", kappa=0.0).fit(pos, prov, res).sigma(pos[:1], prov[:1])
    np.testing.assert_allclose(near[0], outer(res[prov == prov[0]]).mean(axis=0), rtol=1e-9)
    # an unseen province falls back to the global matrix
    new = EllipseUncertainty("province").fit(pos, prov, res).sigma(pos[:1], np.array(["Z"]))
    np.testing.assert_allclose(new[0], outer(res).mean(axis=0))


@pytest.mark.parametrize("variant", ["global", "province", "local"])
def test_coverage_matches_the_level_on_held_out_samples(variant):
    prov = PROV[np.arange(300) % 3]
    pos = plane_km(np.linspace(37, 42, 300), np.linspace(-8, 0, 300))
    tp = PROV[np.arange(2000) % 3]
    tpos = plane_km(np.linspace(37, 42, 2000), np.linspace(-8, 0, 2000))
    hits = {0.8: [], 0.9: []}
    for seed in range(12):  # one calibration set has a coverage sd of about 0.02
        train = _cloud(300, angle=0.6, seed=2 * seed)
        test = _cloud(2000, angle=0.6, seed=2 * seed + 1)
        eu = EllipseUncertainty(variant, k_local=60).fit(pos, prov, train)
        score = eu.score(test, eu.sigma(tpos, tp))
        for lv in hits:
            hits[lv].append((score <= eu.q_[lv]).mean())
    for lv, h in hits.items():
        assert np.mean(h) == pytest.approx(lv, abs=0.015)


def test_ellipse_of_an_anisotropic_cloud_is_smaller_than_the_circle():
    train = _cloud(500, sx=60, sy=30, seed=11)
    prov = PROV[np.arange(500) % 3]
    pos = plane_km(np.linspace(37, 42, 500), np.linspace(-8, 0, 500))
    eu = EllipseUncertainty("global").fit(pos, prov, train)
    circle = np.quantile(np.hypot(*train.T), 0.9)
    area = ellipse_area(eu.sigma(pos[:1], prov[:1]), eu.q_[0.9])[0]
    assert area < 0.85 * np.pi * circle**2  # ~ half the area for a 2:1 cloud


def test_adaptive_scale_widens_the_region_of_hard_places():
    res = _cloud(200, seed=6)
    s = np.where(np.arange(200) % 2 == 0, 0.7, 1.4)
    res = res * s[:, None]
    prov = PROV[np.arange(200) % 3]
    pos = plane_km(np.linspace(37, 42, 200), np.linspace(-8, 0, 200))
    eu = EllipseUncertainty("global", adaptive=True).fit(pos, prov, res, s)
    out = eu.predict(pos[:2], prov[:2], np.array([0.7, 1.4]))
    assert out["t_90"][1] == pytest.approx(2 * out["t_90"][0])
    plain = EllipseUncertainty("global", adaptive=False).fit(pos, prov, res, s)
    assert plain.predict(pos[:2], prov[:2], np.array([0.7, 1.4]))["t_90"][0] == plain.q_[0.9]


def test_anisotropy_recovers_axes_and_orientation():
    res = _cloud(20000, sx=80.0, sy=40.0, angle=0.0, seed=7)
    a = anisotropy(res)
    assert a["eigenvalue_ratio"] == pytest.approx(4.0, rel=0.1)
    assert a["rms_east_km"] == pytest.approx(80.0, rel=0.05)
    assert a["azimuth_major_deg"] == pytest.approx(90.0, abs=5)
    off = anisotropy(res + [500.0, 0.0], centered=True)
    assert off["eigenvalue_ratio"] == pytest.approx(a["eigenvalue_ratio"], rel=0.05)
    assert off["bias_east_km"] == pytest.approx(500.0, abs=2)


def test_report_coverage_and_area_are_computed_per_place():
    ell = pd.DataFrame(
        {
            "data": "d", "model": "m", "City": ["a", "b"], "post": "none", "variant": "global",
            "adaptive": True, "scale": [1.0, 2.0], "east_km": 0.0, "north_km": 0.0,
            "sxx": 400.0, "sxy": 0.0, "syy": 100.0, "d_km": [1.9, 2.5], "q_90": 1.0, "q_80": 0.5,
        }
    )  # fmt: skip
    circ = pd.DataFrame(
        {
            "City": ["a", "b"], "post": "none", "is_original98": True, "province": "A",
            "err_km": [15.0, 15.0], "radius_80": [10.0, 20.0], "radius_90": [20.0, 40.0],
            "radius_80_global": 1.0, "radius_90_global": 1.0,
        }
    )  # fmt: skip
    out = circle_vs_ellipse(ell, circ, [90]).set_index("City")
    # ellipse threshold t = q * scale = 1 and 2: d = 1.9 > 1 (miss), 2.5 > 2 (miss)
    assert out.hit_ellipse.tolist() == [False, False]
    assert out.hit_circle.tolist() == [True, True]  # 15 <= 20, 15 <= 40
    np.testing.assert_allclose(out.area_ellipse, [np.pi * 1 * 200, np.pi * 4 * 200])
    np.testing.assert_allclose(out.area_circle, [np.pi * 400, np.pi * 1600])


def test_decision_rule():
    dec = {"min_area_reduction": 0.10, "coverage_tolerance": 0.03}
    ok = pd.Series({"coverage_ellipse": 0.89, "level": 90, "area_ratio_of_means": 0.85})
    assert decide(ok, dec)["ellipses_help"]
    small = ok.copy()
    small["area_ratio_of_means"] = 0.95
    assert not decide(small, dec)["ellipses_help"]
    low = pd.Series({"coverage_ellipse": 0.80, "level": 90, "area_ratio_of_means": 0.7})
    assert not decide(low, dec)["ellipses_help"]


def _cell(df, ref):
    stored = pd.DataFrame(
        {
            "repeat": 1, "fold": 1, "post": "none", "pred_lat": [ref.Modern_Lat.iloc[0] + 0.3],
            "pred_lon": [ref.Modern_Lon.iloc[0] + 0.2], "scale": [1.0],
        }
    )  # fmt: skip
    cfg = {"variants": ["global", "province", "local"], "adaptive": [True, False],
           "kappa": 10.0, "k_local": 10}  # fmt: skip
    return Cell(df, "all", MODELS["province_pooled"], UNC, cfg, 5, 42, stored)


def test_held_out_place_never_influences_its_own_ellipse():
    import src.run_ellipses as mod

    df = synthetic_places(60, noise_deg=0.2)
    folds = [(1, 1, np.arange(1, 60), np.array([0]))]
    mod._CELL = _cell(df, df)
    base = pd.DataFrame(_run_fold(folds[0]))
    bad = df.copy()
    bad.loc[0, "Modern_Lat"] += 5.0
    mod._CELL = _cell(bad, df)
    moved = pd.DataFrame(_run_fold(folds[0]))
    cols = ["sxx", "sxy", "syy", "q_80", "q_90", "scale"]
    np.testing.assert_allclose(base[cols], moved[cols])
    assert len(base) == 6 and (moved.d_km > base.d_km).all()
