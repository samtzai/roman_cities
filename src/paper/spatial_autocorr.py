"""
Stage ``paper_spatial``: spatial structure of the order-1 residuals of the 98.

* Moran's I of each residual component (degrees) with k-nearest-neighbour weights
  (``knn``) and distance bands (``band_km``) on the true sites (UTM 30N km), ``n_perm``
  permutations; local Moran (LISA) with a Benjamini-Hochberg false discovery rate ``lisa_fdr``;
* Lagrange-multiplier tests (error, lag and their robust forms) of the OLS map (kNN weights);
* the empirical semivariogram of the residual vectors (east/north km) with an exponential fit;
* leave-one-out of a GLS map with exponential residual covariance (trend + simple kriging of
  the residuals, covariance refitted on every training fold) against OLS, kriged at the held-out
  city's true site (an oracle that measures the spatial structure of the error) and at its
  order-1 predicted position (what can be done for a place of unknown site). (A spatial-error
  model by maximum likelihood is not used: with these weights its lambda runs to the boundary.)

    python3 -m src.paper.spatial_autocorr --data outputs/paper/data/places98.csv \\
        --output-dir outputs/paper/spatial
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize

from src.paper.core import error_km, poly_terms, residuals_en
from src.utils.io import write_json
from src.utils.params import load_params


def site_km(df: pd.DataFrame) -> np.ndarray:
    from src.site_prior import to_km

    return to_km(df.Modern_Lat.to_numpy(float), df.Modern_Lon.to_numpy(float))


def bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values."""
    p = np.asarray(p, float)
    n = len(p)
    o = np.argsort(p)
    adj = np.empty(n)
    adj[o] = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(adj, 1.0)


def semivariogram(xy: np.ndarray, r: np.ndarray, bins: list[float]) -> pd.DataFrame:
    """Semivariance of residual vectors ``r`` (rows) by distance bin (``mean |r_i - r_j|² / 2``)."""
    i, j = np.triu_indices(len(xy), 1)
    h = np.hypot(*(xy[i] - xy[j]).T)
    g = 0.5 * ((r[i] - r[j]) ** 2).sum(1)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        s = (h >= lo) & (h < hi)
        rows.append(
            {
                "lo_km": lo,
                "hi_km": hi,
                "h_km": float(h[s].mean()) if s.any() else np.nan,
                "gamma_km2": float(g[s].mean()) if s.any() else np.nan,
                "pairs": int(s.sum()),
            }
        )
    return pd.DataFrame(rows)


def exp_model(h, nugget, psill, rng):
    return nugget + psill * (1 - np.exp(-np.asarray(h) / rng))


def fit_exponential(vg: pd.DataFrame, total: float) -> dict:
    v = vg.dropna()
    w = v.pairs.to_numpy(float)

    def loss(t):
        nug, ps, rg = t
        return (w * (v.gamma_km2 - exp_model(v.h_km, nug, ps, rg)) ** 2).sum()

    best = None
    for r0 in (25.0, 50.0, 100.0, 200.0):
        res = optimize.minimize(
            loss,
            [0.7 * total, 0.3 * total, r0],
            method="L-BFGS-B",
            bounds=[(0, 2 * total), (0, 2 * total), (5, 2000)],
        )
        if best is None or res.fun < best.fun:
            best = res
    nug, ps, rg = best.x
    return {
        "nugget_km2": float(nug),
        "partial_sill_km2": float(ps),
        "range_km": float(rg),
        "nugget_share": float(nug / max(nug + ps, 1e-9)),
    }


def gls_kriging_loo(
    df: pd.DataFrame, xy: np.ndarray, bins: list[float], at: str = "site"
) -> tuple[np.ndarray, list]:
    """Leave-one-out (lat, lon) predictions of a GLS map + simple kriging of its residuals.

    The exponential covariance (nugget, partial sill, range) is refitted on every training fold
    (semivariogram of the training residual vectors), so the held-out city is never used.
    ``at`` is where the held-out residual is kriged: ``site``, the town's true modern site (an
    oracle: it measures how spatially structured the error is, but a user of a new place does not
    know that site), or ``pred``, the town's order-1 (OLS, training fold) predicted position,
    which is what can be done for a place whose site is unknown (as the web calculator does).
    """
    from src.site_prior import to_km

    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, 1)
    y = df[["Modern_Lat", "Modern_Lon"]].to_numpy(float)
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    out, fits = np.zeros_like(y), []
    for i in range(len(df)):
        tr = np.r_[0:i, i + 1 : len(df)]
        b0 = np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
        r = residuals_en(df.iloc[tr].reset_index(drop=True), xd[tr] @ b0)
        fit = fit_exponential(semivariogram(xy[tr], r, bins), float((r**2).sum(1).mean()))
        fits.append(fit)
        c = fit["partial_sill_km2"] * np.exp(-d / fit["range_km"])
        cov = c[np.ix_(tr, tr)] + fit["nugget_km2"] * np.eye(len(tr))
        ci = np.linalg.inv(cov)
        b = np.linalg.solve(xd[tr].T @ ci @ xd[tr], xd[tr].T @ ci @ y[tr])
        if at == "site":
            c_i = c[i, tr]
        else:
            p0 = xd[i] @ b0
            loc = np.asarray(to_km(np.atleast_1d(p0[0]), np.atleast_1d(p0[1])), float).ravel()
            c_i = fit["partial_sill_km2"] * np.exp(
                -np.hypot(*(xy[tr] - loc[None, :]).T) / fit["range_km"]
            )
        out[i] = xd[i] @ b + (c_i @ ci) @ (y[tr] - xd[tr] @ b)
    return out, fits


def run_spatial(df: pd.DataFrame, cfg: dict, seed: int) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    import esda
    import libpysal
    from spreg import OLS as SPREG_OLS

    xy = site_km(df)
    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, 1)
    y = df[["Modern_Lat", "Modern_Lon"]].to_numpy(float)
    b = np.linalg.lstsq(xd, y, rcond=None)[0]
    e = y - xd @ b
    comps = {"lat": e[:, 0], "lon": e[:, 1]}
    moran, lm = [], {}
    lisa = pd.DataFrame({"City": df.City})
    weights = {f"knn{k}": libpysal.weights.KNN.from_array(xy, k=int(k)) for k in cfg["knn"]}
    for band in cfg["band_km"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            weights[f"band{band}"] = libpysal.weights.DistanceBand.from_array(
                xy, threshold=float(band), binary=True, silence_warnings=True
            )
    for name, w in weights.items():
        w.transform = "r"
        for k, v in comps.items():
            np.random.seed(seed)  # noqa: NPY002 - esda permutes with the global generator
            mi = esda.Moran(v, w, permutations=int(cfg["n_perm"]))
            moran.append(
                {
                    "weights": name,
                    "coord": k,
                    "I": float(mi.I),
                    "EI": float(mi.EI),
                    "z": float(mi.z_norm),
                    "p_norm": float(mi.p_norm),
                    "p_sim": float(mi.p_sim),
                }
            )
    w0 = weights[f"knn{cfg['main_knn']}"]
    for k, v in comps.items():
        loc = esda.Moran_Local(v, w0, permutations=int(cfg["n_perm"]), seed=seed)
        lisa[f"Ii_{k}"] = loc.Is
        lisa[f"p_{k}"] = loc.p_sim
        lisa[f"q_{k}"] = bh(loc.p_sim)
        lisa[f"quad_{k}"] = loc.q
        col = "Modern_Lat" if k == "lat" else "Modern_Lon"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            so = SPREG_OLS(df[col].to_numpy(float).reshape(-1, 1), xd[:, 1:], w=w0, spat_diag=True)
        lm[k] = {
            "lm_error_p": float(so.lm_error[1]),
            "lm_lag_p": float(so.lm_lag[1]),
            "rlm_error_p": float(so.rlm_error[1]),
            "rlm_lag_p": float(so.rlm_lag[1]),
        }
    r_en = residuals_en(df, xd @ b)
    vg = semivariogram(xy, r_en, cfg["bins_km"])
    fit = fit_exponential(vg, float((r_en**2).sum(1).mean()))
    ols_loo = np.zeros_like(y)
    for i in range(len(df)):
        tr = np.r_[0:i, i + 1 : len(df)]
        ols_loo[i] = xd[i] @ np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
    gls, fold_fits = gls_kriging_loo(df, xy, cfg["bins_km"])
    gls_pred, _ = gls_kriging_loo(df, xy, cfg["bins_km"], at="pred")
    e_ols, e_gls, e_pred = error_km(df, ols_loo), error_km(df, gls), error_km(df, gls_pred)
    from scipy import stats as st

    loo = {
        "ols_mae_km": float(e_ols.mean()),
        "gls_mae_km": float(e_gls.mean()),
        "wilcoxon_p": float(st.wilcoxon(e_gls, e_ols).pvalue),
        "at": "site (oracle: kriged at the held-out town's true site)",
        "gls_pred_mae_km": float(e_pred.mean()),
        "gls_pred_median_km": float(np.median(e_pred)),
        "gls_pred_wilcoxon_p": float(st.wilcoxon(e_pred, e_ols).pvalue),
        "gls_pred_at": "order-1 predicted position (usable for a place of unknown site)",
        "fold_range_km_median": float(np.median([f["range_km"] for f in fold_fits])),
        "fold_nugget_share_median": float(np.median([f["nugget_share"] for f in fold_fits])),
    }
    n_lisa = {k: int((lisa[f"q_{k}"] < cfg["lisa_fdr"]).sum()) for k in comps}
    n_lisa_raw = {k: int((lisa[f"p_{k}"] < 0.05).sum()) for k in comps}
    metrics = {
        "moran": moran,
        "lm": lm,
        "variogram_fit": fit,
        "loo": loo,
        "lisa_significant_fdr": n_lisa,
        "lisa_significant_raw05": n_lisa_raw,
        "main_weights": f"knn{cfg['main_knn']}",
    }
    lisa["gls_error_km"], lisa["ols_error_km"] = e_gls, e_ols
    lisa["gls_pred_error_km"] = e_pred
    return metrics, vg, lisa


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--output-dir", default="outputs/paper/spatial")
    args = ap.parse_args(argv)
    p = load_params()
    df = pd.read_csv(args.data)
    metrics, vg, lisa = run_spatial(df, p["paper"]["spatial_autocorr"], p["random_seed"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics["moran"]).to_csv(out / "moran.csv", index=False)
    vg.to_csv(out / "variogram.csv", index=False)
    lisa.to_csv(out / "lisa.csv", index=False)
    write_json(metrics, out / "metrics.json")
    print(pd.DataFrame(metrics["moran"]).round(4).to_string(index=False))
    print(metrics["lm"], metrics["variogram_fit"], metrics["loo"], metrics["lisa_significant_fdr"])


if __name__ == "__main__":
    main()
