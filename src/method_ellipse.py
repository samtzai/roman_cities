"""
Global-Σ ellipses of the circle methods of the calculator (68 % and 95 % conformal regions).

The calculator used to draw 80 % and 90 % conformal circles around the predictions of the
baseline / reference / best methods. Following the paper (conformal 68 % and 95 % regions on
the shape of the residual covariance), every method now gets an ellipse of the same kind:

* ``Σ`` is the uncentred second-moment matrix of the method's leave-one-out residual vectors
  (true site minus prediction, east / north km at the true latitude) over its evaluation places;
* the 1σ ellipse is ``rᵀ Σ⁻¹ r ≤ 1`` (its coverage is kept as a normality diagnostic);
* the 68 % and 95 % regions are ``rᵀ Σ⁻¹ r ≤ q²`` with ``q68`` / ``q95`` the finite-sample conformal
  quantiles of the leave-one-out Mahalanobis scores, each place scored with the Σ of the *other*
  places (no place helps to define the shape on which it is scored).

One Σ per method in Hispania; one per region in the Empire (``group`` column).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.paper.core import conformal_quantile, east_north_km, ellipse_axes

LEVEL = 0.95
INNER = 0.68


def residuals(df: pd.DataFrame) -> np.ndarray:
    """(n, 2) east / north km of the true site minus the leave-one-out prediction."""
    return east_north_km(df.true_lat - df.pred_lat, df.true_lon - df.pred_lon, df.true_lat)


def global_ellipse(r: np.ndarray, level: float = LEVEL, inner: float = INNER) -> dict[str, Any]:
    """Σ, its 1σ axes, the conformal ``q68``/``q95`` and the leave-one-out coverages of ``r``."""
    r = np.asarray(r, float)
    n = len(r)
    tot = r.T @ r
    own = np.einsum("ni,nj->nij", r, r)
    s_o = (tot[None] - own) / (n - 1)  # Σ without each place
    inv = np.linalg.inv(s_o)
    d = np.sqrt(np.einsum("ni,nij,nj->n", r, inv, r))
    q = conformal_quantile(d, level)
    q68 = conformal_quantile(d, inner)
    s = tot / n
    a, b, az = ellipse_axes(s)
    return {
        "sigma": [[float(s[0, 0]), float(s[0, 1])], [float(s[1, 0]), float(s[1, 1])]],
        "a_km": a,
        "b_km": b,
        "azimuth_deg": az,
        "q68": float(q68),
        "q95": float(q),
        "level": level,
        "inner_level": inner,
        "n": int(n),
        "cov_1sigma": float((d <= 1.0).mean()),
        "cov_68": float((d <= q68).mean()),
        "cov_95": float((d <= q).mean()),
    }


def method_ellipse(loo: pd.DataFrame, places: pd.Series | None = None) -> dict[str, Any]:
    """Ellipse of one method from its leave-one-out predictions (rows of the evaluation set)."""
    df = loo if places is None else loo[places]
    return global_ellipse(residuals(df))


def region_ellipses(loo: pd.DataFrame, group: str = "region_id") -> dict[str, dict[str, Any]]:
    """One ellipse per region (Empire)."""
    return {str(g): global_ellipse(residuals(sub)) for g, sub in loo.groupby(group) if len(sub) > 3}


def mahal(r: np.ndarray, sigma) -> np.ndarray:
    """Mahalanobis length of rows ``r`` (east, north km) under one 2x2 ``sigma``."""
    s = np.asarray(sigma, float)
    return np.sqrt(np.einsum("ni,ij,nj->n", np.atleast_2d(r), np.linalg.inv(s), np.atleast_2d(r)))


ELLIPSE_COLS = ("a_km", "b_km", "azimuth_deg", "q68", "q95", "s_ee", "s_en", "s_nn")


def ellipse_of(method: dict[str, Any], region: str | None = None) -> dict[str, Any] | None:
    """The ellipse record of a method (``models.json``), for one region in the Empire."""
    ell = method.get("ellipse")
    if not ell:
        return None
    if "regions" in ell:
        return ell["regions"].get(str(region)) if region is not None else None
    return ell


def ellipse_columns(method: dict[str, Any], regions=None, n: int | None = None) -> pd.DataFrame:
    """Per-row ellipse columns (1σ axes, azimuth, q68, q95, Σ) of a method's predictions."""
    keys = list(regions) if regions is not None else [None] * int(n or 0)
    rows = []
    for r in keys:
        e = ellipse_of(method, r)
        if e is None:
            rows.append(dict.fromkeys(ELLIPSE_COLS, np.nan))
            continue
        s = e["sigma"]
        rows.append({"a_km": e["a_km"], "b_km": e["b_km"], "azimuth_deg": e["azimuth_deg"],
                     "q68": e.get("q68", np.nan), "q95": e["q95"], "s_ee": s[0][0], "s_en": s[0][1],
                     "s_nn": s[1][1]})  # fmt: skip
    return pd.DataFrame(rows, columns=list(ELLIPSE_COLS))
