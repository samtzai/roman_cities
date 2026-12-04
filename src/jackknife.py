"""
Jackknife of the fitted map, from the leave-one-out replicates of the ``cv`` stage.

Every leave-one-out fold fits the map on all places but one (``maps.json``). Their mean is the
final map; their spread is a jackknife estimate of how much each part of the map depends on which
places were used: ``var = (n - 1) / n * sum_i (x_i - mean)^2``. Evaluated at the nodes of
Ptolemy's lat/lon grid it shows where the corrected grid is stable and where it is not (few
places, edges, province borders).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.model import average_models, model_from_dict
from src.site_prior import to_km
from src.utils.io import read_json


def load_loo_maps(cv_dir: str | Path, key: dict[str, Any]) -> list[dict[str, Any]]:
    """Jackknife replicates of the leave-one-out cell ``key`` (data, model).

    Folds that hold out a place outside the training pool (the 143 new places when training on
    the 98 originals) fit the very same map as the full data and are not replicates.
    """
    path = Path(cv_dir) / "loo" / key["data"] / key["model"] / "maps.json"
    return [r["model"] for r in read_json(path) if r["in_pool"]]


def mean_map(maps: list[dict[str, Any]]):
    """The jackknife-mean map (a ``LinearMap`` or ``ProvinceLinear``)."""
    return average_models(maps)


def node_spread(maps: list[dict[str, Any]], nodes: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Jackknife mean position and covariance of the corrected position of grid nodes.

    ``nodes`` needs ``Ptolemy_Lat``, ``Ptolemy_Lon`` and ``province`` columns. Returns the mean
    ``lat`` / ``lon`` (degrees), the 2x2 covariance in km² (``cov``, east/north axes) and the
    standard error ``se_km`` (square root of the trace).
    """
    pred = np.stack([model_from_dict(m).predict(nodes) for m in maps])  # (n, nodes, 2)
    n = len(maps)
    mean = pred.mean(axis=0)
    xy = np.stack([to_km(p[:, 0], p[:, 1]) for p in pred])
    dev = xy - xy.mean(axis=0)
    cov = (n - 1) / n * np.einsum("nki,nkj->kij", dev, dev)
    return {
        "lat": mean[:, 0],
        "lon": mean[:, 1],
        "cov": cov,
        "se_km": np.sqrt(np.trace(cov, axis1=1, axis2=2)),
    }
