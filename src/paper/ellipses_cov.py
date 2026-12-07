"""
Stage ``paper_ellipses``: the classical 1σ error ellipse of the 98 (the core of the paper).

Σ is the covariance of the residual vectors (east, north km) of the map. The kσ ellipse is
``rᵀ Σ⁻¹ r ≤ k²``; under bivariate normality its coverage is ``1 - exp(-k²/2)`` (39.3 % at 1σ).
For every order (``degrees``) and every city held out (leave-one-out), Σ is estimated from the
training residuals only (``Σ = RᵀR / (m - p)``) and the held-out city counts as covered when its
Mahalanobis distance ``d ≤ k``. Variants of Σ: ``global``; ``province`` (the province's own
covariance shrunk towards the global one with weight ``province_kappa`` places); ``local`` (the
``k_local`` training cities nearest to the prediction, shrunk with ``kappa``); ``global_h0`` (Σ
inflated by ``1 + h0``, the prediction variance of a new city); ``spatial`` (Σ of the training
fold of each spatial block). ``k_sigma`` are the ellipses of the paper (1σ);
``tail_diagnostic_k`` (3σ) is only a check of the tails for the supplementary material.

Also: Σ of the full fit, its 1σ semi-axes and azimuth with pairs-bootstrap intervals, and Box's
M test of equal covariance across the three provinces.

    python3 -m src.paper.ellipses_cov --data outputs/paper/data/places98.csv \\
        --splits outputs/paper/splits/splits.json --output-dir outputs/paper/ellipses
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.paper.core import (
    ellipse_axes,
    gaussian_coverage,
    poly_terms,
    residuals_en,
    wilson,
)
from src.paper.splits import folds_of, load_splits
from src.utils.io import write_json
from src.utils.params import load_params

Y_COLS = ["Modern_Lat", "Modern_Lon"]


def shrink(s_own: np.ndarray, n_own: int, s_glob: np.ndarray, kappa: float) -> np.ndarray:
    return (n_own * s_own + kappa * s_glob) / (n_own + kappa)


def local_cov(r: np.ndarray, xy: np.ndarray, at: np.ndarray, k: int, s_glob, kappa) -> np.ndarray:
    """Σ of the ``k`` residual vectors whose sites ``xy`` are nearest to ``at``, shrunk."""
    nb = np.argsort(np.hypot(*(xy - at).T))[:k]
    return shrink(r[nb].T @ r[nb] / len(nb), len(nb), s_glob, kappa)


def km_xy(lat, lon) -> np.ndarray:
    from src.site_prior import to_km

    return to_km(np.asarray(lat, float), np.asarray(lon, float))


def loo_distances(df: pd.DataFrame, degree: int, cfg: dict) -> pd.DataFrame:
    """Per held-out city: residual (east, north) and its Mahalanobis distance under each Σ."""
    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, degree)
    y = df[Y_COLS].to_numpy(float)
    n, p = xd.shape
    prov = df.province.to_numpy()
    rows = []
    for i in range(n):
        tr = np.r_[0:i, i + 1 : n]
        b = np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
        fit_tr = xd[tr] @ b
        r_tr = residuals_en(df.iloc[tr], fit_tr)
        s = r_tr.T @ r_tr / (len(tr) - p)
        pred = xd[i] @ b
        r0 = residuals_en(df.iloc[[i]], pred[None])[0]
        h0 = float(xd[i] @ np.linalg.pinv(xd[tr].T @ xd[tr]) @ xd[i])
        m = prov[tr] == prov[i]
        s_p = shrink(r_tr[m].T @ r_tr[m] / max(m.sum(), 1), int(m.sum()), s, cfg["province_kappa"])
        s_l = local_cov(
            r_tr,
            km_xy(fit_tr[:, 0], fit_tr[:, 1]),
            km_xy([pred[0]], [pred[1]])[0],
            cfg["k_local"],
            s,
            cfg["kappa"],
        )

        def dist(c, r0=r0):
            return float(np.sqrt(r0 @ np.linalg.solve(c, r0)))

        rows.append(
            {
                "City": df.City.iloc[i],
                "degree": degree,
                "pred_lat": pred[0],
                "pred_lon": pred[1],
                "east_km": r0[0],
                "north_km": r0[1],
                "h0": h0,
                "d_global": dist(s),
                "d_global_h0": dist(s * (1 + h0)),
                "d_province": dist(s_p),
                "d_local": dist(s_l),
            }
        )
    return pd.DataFrame(rows)


def spatial_distances(df: pd.DataFrame, degree: int, folds) -> np.ndarray:
    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, degree)
    y = df[Y_COLS].to_numpy(float)
    p = xd.shape[1]
    d = np.full(len(df), np.nan)
    for te in folds:
        tr = np.setdiff1d(np.arange(len(df)), te)
        b = np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
        r_tr = residuals_en(df.iloc[tr], xd[tr] @ b)
        s = r_tr.T @ r_tr / (len(tr) - p)
        r0 = residuals_en(df.iloc[te], xd[te] @ b)
        d[te] = np.sqrt(np.einsum("ij,jk,ik->i", r0, np.linalg.inv(s), r0))
    return d


def coverage_rows(d: np.ndarray, degree: int, variant: str, ks, role: str) -> list[dict]:
    rows = []
    for k in ks:
        n_in, n = int((d <= k).sum()), len(d)
        exp = gaussian_coverage(k)
        lo, hi = wilson(n_in, n)
        rows.append(
            {
                "degree": degree,
                "sigma": variant,
                "k": float(k),
                "role": role,
                "expected": exp,
                "observed": n_in / n,
                "n_in": n_in,
                "n": n,
                "lo": lo,
                "hi": hi,
                "binom_p": float(stats.binomtest(n_in, n, exp).pvalue),
            }
        )
    return rows


def full_fit_axes(df: pd.DataFrame, degree: int, n_boot: int, seed: int) -> dict:
    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, degree)
    y = df[Y_COLS].to_numpy(float)
    n, p = xd.shape

    def cov_of(idx):
        b = np.linalg.lstsq(xd[idx], y[idx], rcond=None)[0]
        r = residuals_en(df.iloc[idx], xd[idx] @ b)
        return r.T @ r / (len(idx) - p)

    s = cov_of(np.arange(n))
    a, b, az = ellipse_axes(s)
    rng = np.random.default_rng(seed)
    bs = np.array([ellipse_axes(cov_of(rng.integers(0, n, n))) for _ in range(n_boot)])
    daz = ((bs[:, 2] - az + 90) % 180) - 90
    q = [2.5, 97.5]
    return {
        "degree": degree,
        "sigma_e_km": float(np.sqrt(s[0, 0])),
        "sigma_n_km": float(np.sqrt(s[1, 1])),
        "rho": float(s[0, 1] / np.sqrt(s[0, 0] * s[1, 1])),
        "a_km": a,
        "b_km": b,
        "azimuth_deg": az,
        "ratio": a / b,
        "a_lo": float(np.percentile(bs[:, 0], q[0])),
        "a_hi": float(np.percentile(bs[:, 0], q[1])),
        "b_lo": float(np.percentile(bs[:, 1], q[0])),
        "b_hi": float(np.percentile(bs[:, 1], q[1])),
        "az_lo": float(az + np.percentile(daz, q[0])),
        "az_hi": float(az + np.percentile(daz, q[1])),
        "ratio_lo": float(np.percentile(bs[:, 0] / bs[:, 1], q[0])),
        "ratio_hi": float(np.percentile(bs[:, 0] / bs[:, 1], q[1])),
        "area_1sigma_km2": float(np.pi * a * b),
        "cov": s.tolist(),
    }


def box_m(df: pd.DataFrame) -> dict:
    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, 1)
    y = df[Y_COLS].to_numpy(float)
    r = residuals_en(df, xd @ np.linalg.lstsq(xd, y, rcond=None)[0])
    provs = sorted(df.province.unique())
    g = [r[df.province.to_numpy() == pv] for pv in provs]
    ni = np.array([len(q) for q in g])
    si = [np.cov(q.T) for q in g]
    k, p = len(g), 2
    sp = sum((ni[i] - 1) * si[i] for i in range(k)) / (ni.sum() - k)
    m = (ni.sum() - k) * np.log(np.linalg.det(sp)) - sum(
        (ni[i] - 1) * np.log(np.linalg.det(si[i])) for i in range(k)
    )
    c = (
        (np.sum(1 / (ni - 1)) - 1 / (ni.sum() - k))
        * (2 * p * p + 3 * p - 1)
        / (6 * (p + 1) * (k - 1))
    )
    chi = m * (1 - c)
    dof = p * (p + 1) * (k - 1) / 2
    axes = {
        pv: dict(
            zip(("a_km", "b_km", "azimuth_deg"), ellipse_axes(np.cov(q.T, bias=True)), strict=True)
        )
        | {"n": len(q)}
        for pv, q in zip(provs, g, strict=True)
    }
    return {
        "chi2": float(chi),
        "df": float(dof),
        "p": float(stats.chi2.sf(chi, dof)),
        "provinces": axes,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--splits", default="outputs/paper/splits/splits.json")
    ap.add_argument("--output-dir", default="outputs/paper/ellipses")
    args = ap.parse_args(argv)
    p = load_params()
    cfg = p["paper"]["ellipses"]
    df = pd.read_csv(args.data)
    sp = load_splits(args.splits)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    per_city, cov, axes = [], [], []
    for d in cfg["degrees"]:
        loo = loo_distances(df, d, cfg)
        loo["d_spatial"] = spatial_distances(df, d, folds_of(sp, "spatial")[0])
        per_city.append(loo)
        for v in cfg["sigma"]:
            col = f"d_{v}"
            cov += coverage_rows(loo[col].to_numpy(), d, v, cfg["k_sigma"], "paper")
            cov += coverage_rows(loo[col].to_numpy(), d, v, [cfg["tail_diagnostic_k"]], "tail")
        axes.append(full_fit_axes(df, d, int(cfg["bootstrap"]), p["random_seed"]))
    cov_df = pd.DataFrame(cov)
    pd.concat(per_city).to_csv(out / "per_city.csv", index=False)
    cov_df.to_csv(out / "coverage.csv", index=False)
    pd.DataFrame(axes).drop(columns="cov").to_csv(out / "axes.csv", index=False)
    d1 = per_city[0]
    tail = d1[d1.d_global > cfg["tail_diagnostic_k"]].sort_values("d_global", ascending=False)
    write_json(
        {
            "coverage": cov_df.to_dict("records"),
            "axes": axes,
            "box_m": box_m(df),
            "beyond_tail_k": tail[["City", "d_global"]].to_dict("records"),
        },
        out / "metrics.json",
    )
    print(cov_df[cov_df.role == "paper"].round(3).to_string(index=False))
    print(pd.DataFrame(axes).drop(columns="cov").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
