"""
Stage ``paper_poly_compare``: polynomial maps of order 1, 2 and 3 on the 98 cities.

For each order: adjusted R², AIC and BIC per equation (Gaussian OLS) and joint (bivariate
Gaussian likelihood of the residual pair, ``2p + 3`` parameters), the condition number and the
largest leverage of the design, and the out-of-sample error (great-circle km) under
leave-one-out (headline), repeated k-fold and spatial blocks. Nested comparisons: F tests per
equation and the joint likelihood-ratio test (``n (log|S_a| - log|S_b|) ~ χ²(2 Δp)``); paired
Wilcoxon tests of the leave-one-out errors of orders 2 and 3 against order 1 (Holm).

    python3 -m src.paper.poly_compare --data outputs/paper/data/places98.csv \\
        --splits outputs/paper/splits/splits.json --output-dir outputs/paper/poly_compare
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.paper.core import cv_predict, error_km, holm, poly_terms, residuals_en
from src.paper.splits import folds_of, load_splits
from src.utils.io import write_json
from src.utils.params import load_params


def in_sample(df: pd.DataFrame, degree: int) -> dict:
    import statsmodels.api as sm

    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, degree)
    n, p = xd.shape
    out: dict = {"degree": degree, "p_per_eq": p, "p_joint": 2 * p, "n": n}
    res = []
    for k, col in (("lat", "Modern_Lat"), ("lon", "Modern_Lon")):
        m = sm.OLS(df[col].to_numpy(float), xd).fit()
        out[f"adj_r2_{k}"] = float(m.rsquared_adj)
        out[f"aic_{k}"] = float(m.aic)
        out[f"bic_{k}"] = float(m.bic)
        res.append(m.resid)
    e = np.column_stack(res)
    s = e.T @ e / n
    logdet = float(np.log(np.linalg.det(s)))
    ll = -n / 2 * (logdet + 2 * np.log(2 * np.pi) + 2)
    kpar = 2 * p + 3
    out.update(
        aic_joint=float(-2 * ll + 2 * kpar),
        bic_joint=float(-2 * ll + np.log(n) * kpar),
        logdet_s=logdet,
        cond_centered=float(np.linalg.cond(xd)),
        max_leverage=float(np.diag(xd @ np.linalg.pinv(xd.T @ xd) @ xd.T).max()),
    )
    return out


def nested_tests(df: pd.DataFrame, pairs, logdet: dict) -> list[dict]:
    import statsmodels.api as sm

    n = len(df)
    fits = {}
    for d in {d for pr in pairs for d in pr}:
        xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, d)
        for k, col in (("lat", "Modern_Lat"), ("lon", "Modern_Lon")):
            fits[(d, k)] = sm.OLS(df[col].to_numpy(float), xd).fit()
    rows = []
    for a, b in pairs:
        for k in ("lon", "lat"):
            f, p, dfd = fits[(b, k)].compare_f_test(fits[(a, k)])
            rows.append(
                {
                    "test": f"F_{k}",
                    "a": a,
                    "b": b,
                    "stat": float(f),
                    "df": float(dfd),
                    "p": float(p),
                }
            )
        q = 2 * (fits[(b, "lat")].df_model - fits[(a, "lat")].df_model)
        lr = n * (logdet[a] - logdet[b])
        rows.append(
            {
                "test": "LRT_joint",
                "a": a,
                "b": b,
                "stat": float(lr),
                "df": float(q),
                "p": float(stats.chi2.sf(lr, q)),
            }
        )
    return rows


def summarise_errors(e: np.ndarray) -> dict:
    return {
        "mae_km": float(e.mean()),
        "median_km": float(np.median(e)),
        "q90_km": float(np.quantile(e, 0.9)),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--splits", default="outputs/paper/splits/splits.json")
    ap.add_argument("--output-dir", default="outputs/paper/poly_compare")
    args = ap.parse_args(argv)
    p = load_params()
    cfg = p["paper"]["poly_compare"]
    df = pd.read_csv(args.data)
    sp = load_splits(args.splits)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, preds, loo_err = [], [], {}
    for d in cfg["degrees"]:
        r = in_sample(df, d)
        loo = cv_predict(df, d, folds_of(sp, "loo")[0])
        e = error_km(df, loo)
        loo_err[d] = e
        r.update({f"loo_{k}": v for k, v in summarise_errors(e).items()})
        r["loo_mae_deg_lat"] = float(np.abs(loo[:, 0] - df.Modern_Lat).mean())
        r["loo_mae_deg_lon"] = float(np.abs(loo[:, 1] - df.Modern_Lon).mean())
        r["kfold_mae_km"] = float(
            np.mean([error_km(df, cv_predict(df, d, f)).mean() for f in folds_of(sp, "kfold")])
        )
        for nb in sp["spatial"]:
            pb = cv_predict(df, d, folds_of(sp, "spatial", int(nb))[0])
            eb = error_km(df, pb)
            r[f"spatial{nb}_mae_km"] = float(eb.mean())
            if int(nb) == sp["n_blocks"]:
                r.update({f"spatial_{k}": v for k, v in summarise_errors(eb).items()})
                en = residuals_en(df, pb)
                preds.append(
                    pd.DataFrame(
                        {
                            "City": df.City,
                            "degree": d,
                            "split": "spatial",
                            "pred_lat": pb[:, 0],
                            "pred_lon": pb[:, 1],
                            "error_km": eb,
                            "east_km": en[:, 0],
                            "north_km": en[:, 1],
                        }
                    )
                )
        en = residuals_en(df, loo)
        preds.append(
            pd.DataFrame(
                {
                    "City": df.City,
                    "degree": d,
                    "split": "loo",
                    "pred_lat": loo[:, 0],
                    "pred_lon": loo[:, 1],
                    "error_km": e,
                    "east_km": en[:, 0],
                    "north_km": en[:, 1],
                }
            )
        )
        rows.append(r)
    table = pd.DataFrame(rows)
    logdet = dict(zip(table.degree, table.logdet_s, strict=True))
    nested = pd.DataFrame(nested_tests(df, [tuple(x) for x in cfg["nested"]], logdet))
    w = []
    for d in cfg["degrees"][1:]:
        s = stats.wilcoxon(loo_err[d], loo_err[cfg["degrees"][0]])
        w.append(
            {
                "degree": d,
                "vs": cfg["degrees"][0],
                "stat": float(s.statistic),
                "p": float(s.pvalue),
                "mean_diff_km": float((loo_err[d] - loo_err[cfg["degrees"][0]]).mean()),
            }
        )
    wil = pd.DataFrame(w)
    wil["p_holm"] = holm(wil.p)
    table.to_csv(out / "table.csv", index=False)
    nested.to_csv(out / "nested_tests.csv", index=False)
    wil.to_csv(out / "wilcoxon.csv", index=False)
    pd.concat(preds).to_csv(out / "predictions.csv", index=False)
    best_bic = int(table.loc[table.bic_joint.idxmin(), "degree"])
    best_loo = int(table.loc[table.loo_mae_km.idxmin(), "degree"])
    write_json(
        {
            "by_degree": {int(r["degree"]): r for r in rows},
            "nested": nested.to_dict("records"),
            "wilcoxon": wil.to_dict("records"),
            "best_bic_joint": best_bic,
            "best_loo_mae": best_loo,
        },
        out / "metrics.json",
    )
    print(
        table[["degree", "adj_r2_lon", "adj_r2_lat", "bic_joint", "loo_mae_km", "spatial_mae_km"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
