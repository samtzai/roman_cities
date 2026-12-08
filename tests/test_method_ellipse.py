"""Global-Σ ellipses of the calculator's other models (1σ ellipse + 95 % conformal region)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.method_ellipse import (
    ellipse_columns,
    ellipse_of,
    global_ellipse,
    mahal,
    method_ellipse,
    region_ellipses,
)


def _gauss(n, seed=0, s=(60.0, 40.0), rho=0.3):
    rng = np.random.default_rng(seed)
    cov = np.array([[s[0] ** 2, rho * s[0] * s[1]], [rho * s[0] * s[1], s[1] ** 2]])
    return rng.multivariate_normal([0, 0], cov, size=n), cov


def test_global_ellipse_recovers_the_shape_and_calibrates():
    r, cov = _gauss(4000)
    e = global_ellipse(r)
    np.testing.assert_allclose(np.array(e["sigma"]), cov, atol=0.06 * cov[0, 0])
    assert e["a_km"] > e["b_km"] > 0 and 0 <= e["azimuth_deg"] < 180
    # 1σ: 1 - exp(-1/2) = 39.3 % of a bivariate normal error; 95 % region close to the χ² radius
    assert e["cov_1sigma"] == pytest.approx(1 - np.exp(-0.5), abs=0.03)
    assert e["cov_95"] >= 0.95 and e["q95"] == pytest.approx(np.sqrt(-2 * np.log(0.05)), rel=0.05)


def test_conformal_quantile_is_the_finite_sample_rank():
    r, _ = _gauss(39, seed=3)
    e = global_ellipse(r)
    tot = r.T @ r
    d = [mahal(r[i], (tot - np.outer(r[i], r[i])) / 38)[0] for i in range(39)]
    assert e["q95"] == pytest.approx(np.sort(d)[int(np.ceil(40 * 0.95)) - 1])
    assert e["cov_95"] >= 0.95


def _loo(r, region=None):
    df = pd.DataFrame({"true_lat": 40.0 + r[:, 1] / 110.57, "pred_lat": 40.0, "pred_lon": -4.0})
    df["true_lon"] = -4.0 + r[:, 0] / (111.32 * np.cos(np.radians(df.true_lat)))
    if region is not None:
        df["region_id"] = region
    return df


def test_method_and_region_ellipses_and_columns():
    r, _ = _gauss(300, seed=1)
    m = {"ellipse": method_ellipse(_loo(r))}
    assert m["ellipse"]["n"] == 300 and ellipse_of(m) is m["ellipse"]
    cols = ellipse_columns(m, n=3)
    assert len(cols) == 3 and (cols.q95 == m["ellipse"]["q95"]).all()
    reg = np.where(np.arange(300) < 150, "a", "b")
    em = {"ellipse": {"regions": region_ellipses(_loo(r, reg))}}
    assert set(em["ellipse"]["regions"]) == {"a", "b"}
    assert ellipse_of(em, "a")["n"] == 150
    assert ellipse_of(em, "zz") is None and ellipse_of(em) is None
    c = ellipse_columns(em, regions=["a", "zz"])
    assert np.isfinite(c.iloc[0].q95) and np.isnan(c.iloc[1].q95)


@pytest.mark.parametrize("bundle", ["calculator/models.json", "calculator/empire/models.json"])
def test_bundle_methods_have_calibrated_ellipses(bundle):
    import json
    from pathlib import Path

    p = Path(bundle)
    if not p.exists():
        pytest.skip("bundle not built")
    for m in json.loads(p.read_text("utf-8"))["methods"]:
        ell = m["ellipse"]
        recs = list(ell["regions"].values()) if "regions" in ell else [ell]
        n = sum(e["n"] for e in recs)
        cov1 = sum(e["cov_1sigma"] * e["n"] for e in recs) / n
        cov95 = sum(e["cov_95"] * e["n"] for e in recs) / n
        assert 0.25 < cov1 < 0.6, (m["id"], cov1)
        assert cov95 >= 0.95 - 1e-9, (m["id"], cov95)
