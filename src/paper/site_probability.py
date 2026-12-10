"""
Generic geographic fit of a candidate site to a Ptolemaic position (library, no stage).

Given Ptolemy's (lon, lat) of a city, the order-``degree`` map and the 1σ shape Σ (east, north km)
of the zone where it falls, the Mahalanobis distance ``d`` of a candidate modern site to the
predicted position measures how well the site fits the coordinates: ``P = exp(-d² / 2)`` is 1 at
the prediction, about 0.29 on the boundary of the 68 % conformal region (1.58σ), 0.028 on that of
the 95 % region and 0.011 at 3σ (the probability of a Gaussian error falling *farther* than the
site, Romera et al. 2025's P_out). ``inside_95`` says whether the site lies in the 95 % conformal
region (radius ``q95`` in σ units); the 68 % region is the same test with ``q68``. It is the
geographic-probability criterion of a multi-criteria identification (see
``src/paper/identification.py`` for the worked example of the paper).
"""

from __future__ import annotations

import numpy as np

from src.paper.core import east_north_km


def site_probability(
    pred_lat: float,
    pred_lon: float,
    site_lat,
    site_lon,
    sigma: np.ndarray,
    q95: float | None = None,
) -> dict:
    """Fit of candidate site(s) to a predicted position under the 1σ shape ``sigma`` (km²)."""
    site_lat = np.atleast_1d(np.asarray(site_lat, float))
    site_lon = np.atleast_1d(np.asarray(site_lon, float))
    r = east_north_km(site_lat - pred_lat, site_lon - pred_lon, site_lat)
    d = np.sqrt(np.einsum("ij,jk,ik->i", r, np.linalg.inv(np.asarray(sigma, float)), r))
    out = {"d_sigma": d, "P": np.exp(-0.5 * d * d), "dist_km": np.hypot(*r.T)}
    if q95 is not None:
        out["inside_95"] = d <= q95
    return out
