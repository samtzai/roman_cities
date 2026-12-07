"""
Stage ``paper_influence``: influence and robustness of the order-1 map on the 98.

Leverage, Cook's distance and DFBETAS of every city (both equations); robust refits (Huber and
Tukey bisquare M-estimators); classical, HC3, pairs-bootstrap (``bootstrap`` resamples) and
jackknife standard errors of the six coefficients; and the leave-one-out error of the map
refitted without the influential cities (Cook > 4 / n in either equation).

    python3 -m src.paper.influence --data outputs/paper/data/places98.csv \\
        --output-dir outputs/paper/influence
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.paper.core import cv_predict, error_km, loo_folds, poly_terms
from src.utils.io import write_json
from src.utils.params import load_params

COORDS = (("lat", "Modern_Lat"), ("lon", "Modern_Lon"))
TERMS = ["intercept", "x", "y"]


def run_influence(df: pd.DataFrame, cfg: dict, seed: int):
    import statsmodels.api as sm

    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, 1)
    n, p = xd.shape
    per_city = pd.DataFrame({"City": df.City})
    coef_rows = []
    for k, col in COORDS:
        y = df[col].to_numpy(float)
        m = sm.OLS(y, xd).fit()
        inf = m.get_influence()
        per_city["leverage"] = inf.hat_matrix_diag
        per_city[f"cooks_{k}"] = inf.cooks_distance[0]
        per_city[f"max_abs_dfbetas_{k}"] = np.abs(inf.dfbetas).max(1)
        hc3 = m.get_robustcov_results("HC3").bse
        hub = sm.RLM(y, xd, M=sm.robust.norms.HuberT()).fit()
        tuk = sm.RLM(y, xd, M=sm.robust.norms.TukeyBiweight()).fit()
        jk = np.array(
            [np.linalg.lstsq(np.delete(xd, i, 0), np.delete(y, i), rcond=None)[0] for i in range(n)]
        )
        jse = np.sqrt((n - 1) / n * ((jk - jk.mean(0)) ** 2).sum(0))
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(int(cfg["bootstrap"])):
            i = rng.integers(0, n, n)
            bs.append(np.linalg.lstsq(xd[i], y[i], rcond=None)[0])
        bs = np.array(bs)
        lo, hi = np.percentile(bs, [2.5, 97.5], 0)
        for j, t in enumerate(TERMS):
            coef_rows.append(
                {
                    "coord": k,
                    "term": t,
                    "ols": m.params[j],
                    "ols_se": m.bse[j],
                    "hc3_se": hc3[j],
                    "boot_se": bs[:, j].std(ddof=1),
                    "boot_lo": lo[j],
                    "boot_hi": hi[j],
                    "jack_se": jse[j],
                    "huber": hub.params[j],
                    "tukey": tuk.params[j],
                    "p": m.pvalues[j],
                }
            )
    coefs = pd.DataFrame(coef_rows)
    cut_cook, cut_dfb, cut_lev = 4 / n, 2 / np.sqrt(n), 2 * p / n
    infl = (per_city.cooks_lat > cut_cook) | (per_city.cooks_lon > cut_cook)
    per_city["influential"] = infl
    base = error_km(df, cv_predict(df, 1, loo_folds(n)))
    keep = df[~infl.to_numpy()].reset_index(drop=True)
    xk = poly_terms(keep.Ptolemy_Lon, keep.Ptolemy_Lat, 1)
    bk = np.linalg.lstsq(xk, keep[["Modern_Lat", "Modern_Lon"]].to_numpy(float), rcond=None)[0]
    # leave-one-out of every city with the influential ones never in the training set
    pred = np.zeros((n, 2))
    for i in range(n):
        tr = np.flatnonzero(~infl.to_numpy() & (np.arange(n) != i))
        b = np.linalg.lstsq(
            xd[tr], df[["Modern_Lat", "Modern_Lon"]].to_numpy(float)[tr], rcond=None
        )[0]
        pred[i] = xd[i] @ b
    e_wo = error_km(df, pred)
    metrics = {
        "cutoffs": {"cooks": cut_cook, "dfbetas": cut_dfb, "leverage": cut_lev},
        "n_cooks_gt": {k: int((per_city[f"cooks_{k}"] > cut_cook).sum()) for k, _ in COORDS},
        "n_dfbetas_gt": {
            k: int((per_city[f"max_abs_dfbetas_{k}"] > cut_dfb).sum()) for k, _ in COORDS
        },
        "n_leverage_gt": int((per_city.leverage > cut_lev).sum()),
        "max_cooks": {k: float(per_city[f"cooks_{k}"].max()) for k, _ in COORDS},
        "max_cooks_city": {
            k: per_city.City[int(per_city[f"cooks_{k}"].idxmax())] for k, _ in COORDS
        },
        "influential": per_city.City[infl].tolist(),
        "loo_mae_km": float(base.mean()),
        "loo_mae_km_without_influential_in_training": float(e_wo.mean()),
        "coef_without_influential": bk.tolist(),
        "max_rel_change_huber": float((np.abs(coefs.huber - coefs.ols) / coefs.ols_se).max()),
        "max_rel_change_tukey": float((np.abs(coefs.tukey - coefs.ols) / coefs.ols_se).max()),
    }
    return metrics, coefs, per_city


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--output-dir", default="outputs/paper/influence")
    args = ap.parse_args(argv)
    p = load_params()
    df = pd.read_csv(args.data)
    metrics, coefs, per_city = run_influence(df, p["paper"]["influence"], p["random_seed"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    coefs.to_csv(out / "coefficients.csv", index=False)
    per_city.to_csv(out / "per_city.csv", index=False)
    write_json(metrics, out / "metrics.json")
    print(coefs.round(4).to_string(index=False))
    print({k: v for k, v in metrics.items() if k != "coef_without_influential"})


if __name__ == "__main__":
    main()
