"""Haversine distance and R² metrics."""

import numpy as np

from src.metrics import error_metrics, haversine_km, r2


def test_haversine_known_distance():
    # Madrid -> Barcelona is about 505 km
    d = haversine_km(40.4168, -3.7038, 41.3874, 2.1686)
    assert abs(float(d) - 505) < 5
    assert float(haversine_km(40.0, -3.0, 40.0, -3.0)) == 0.0


def test_r2_perfect_and_mean_prediction():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert r2(y, y) == 1.0
    assert abs(r2(y, np.full(4, y.mean()))) < 1e-12


def test_error_metrics_has_r2_columns():
    rng = np.random.default_rng(0)
    lat, lon = rng.uniform(37, 43, 50), rng.uniform(-8, 2, 50)
    m = error_metrics(lat, lon, lat + rng.normal(0, 0.1, 50), lon + rng.normal(0, 0.1, 50))
    assert {"mae_km", "median_km", "p90_km", "r2_lat", "r2_lon", "r2_km"} <= set(m)
    assert 0.9 < m["r2_km"] <= 1.0
    assert m["median_km"] <= m["p90_km"] <= m["max_km"]
