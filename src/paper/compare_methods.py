"""
Stage ``paper_compare``: the order-1 map against other transformation families on the 98.

Every method is fitted on the training towns of a fold and predicts the held-out towns, with the
same folds (leave-one-out and the 10 spatial blocks of ``paper_splits``) and the same error
(great-circle km against the modern coordinates of the 98):

* ``shift``: the mean offset only (2 parameters);
* ``lon_stretch``: real lon = a + b x lon, real lat = lat + c (3; Hotham's F1);
* ``scale_shift``: a scale and a shift per coordinate (4; the transformation type of Marx 2012,
  Eq. 1, fitted globally);
* ``scale_shift_province``: common scales, one shift per province (8; an analogue of the
  transformation units of Kleineberg et al. with the provinces as units);
* ``helmert``: similarity transformation (scale, rotation, two shifts) on grids with the aspect
  of ``helmert_aspect_lat`` (4; Hotham's F3 / shape fit);
* ``affine``, ``poly2``, ``poly3``: polynomial maps of order 1-3 (6, 12, 20);
* ``affine_kriging``: GLS order-1 map + simple kriging of its residuals, exponential covariance
  refitted on every training fold (``paper_spatial``), kriged at the held-out town's TRUE site:
  an oracle that measures how spatially structured the error is, not a usable accuracy;
* ``affine_kriging_pred``: the same, kriged at the town's order-1 predicted position, which is
  all that is known for a place of unknown site (the web calculator's kriging).

It also reads the per-place errors that Hotham (2026) reports for his own fits (whole-oikoumene
F1-F3, Iberian regional map F4 and Helmert shape), in-sample and on his modern coordinates, for
the towns of the 98 that his analysis set contains (``data/hotham2026_places_hispania.csv``).

    python3 -m src.paper.compare_methods --data outputs/paper/data/places98.csv \\
        --splits outputs/paper/splits/splits.json --output-dir outputs/paper/compare
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.paper.core import LAT0, LON0, error_km, holm, poly_terms
from src.paper.spatial_autocorr import exp_model, fit_exponential, semivariogram, site_km
from src.paper.splits import folds_of, load_splits
from src.utils.io import write_json
from src.utils.params import load_params

Y_COLS = ["Modern_Lat", "Modern_Lon"]
N_PARAMS = {
    "shift": 2,
    "lon_stretch": 3,
    "scale_shift": 4,
    "scale_shift_province": 8,
    "helmert": 4,
    "affine": 6,
    "poly2": 12,
    "poly3": 20,
}


def _lstsq(a, b):
    return np.linalg.lstsq(a, b, rcond=None)[0]


def fit_predict(method: str, tr: pd.DataFrame, te: pd.DataFrame, cfg: dict) -> np.ndarray:
    """``(len(te), 2)`` modern (lat, lon) predicted by ``method`` fitted on ``tr``."""
    ytr = tr[Y_COLS].to_numpy(float)
    xl, yl = tr.Ptolemy_Lon.to_numpy(float) - LON0, tr.Ptolemy_Lat.to_numpy(float) - LAT0
    xt, yt = te.Ptolemy_Lon.to_numpy(float) - LON0, te.Ptolemy_Lat.to_numpy(float) - LAT0
    if method == "shift":
        off = (ytr - np.column_stack([yl + LAT0, xl + LON0])).mean(0)
        return np.column_stack([yt + LAT0, xt + LON0]) + off
    if method == "lon_stretch":
        b = _lstsq(np.column_stack([np.ones_like(xl), xl]), ytr[:, 1])
        c = float((ytr[:, 0] - (yl + LAT0)).mean())
        return np.column_stack([yt + LAT0 + c, b[0] + b[1] * xt])
    if method == "scale_shift":
        bl = _lstsq(np.column_stack([np.ones_like(yl), yl]), ytr[:, 0])
        bo = _lstsq(np.column_stack([np.ones_like(xl), xl]), ytr[:, 1])
        return np.column_stack([bl[0] + bl[1] * yt, bo[0] + bo[1] * xt])
    if method == "scale_shift_province":
        provs = sorted(tr.province.unique())
        dl = (tr.province.to_numpy()[:, None] == np.array(provs)[None]).astype(float)
        dt = (te.province.to_numpy()[:, None] == np.array(provs)[None]).astype(float)
        bl = _lstsq(np.column_stack([dl, yl]), ytr[:, 0])
        bo = _lstsq(np.column_stack([dl, xl]), ytr[:, 1])
        return np.column_stack([dt @ bl[:-1] + bl[-1] * yt, dt @ bo[:-1] + bo[-1] * xt])
    if method == "helmert":
        c = np.cos(np.radians(float(cfg["helmert_aspect_lat"])))
        u, v, ut, vt = xl * c, yl, xt * c, yt
        one, zero = np.ones_like(u), np.zeros_like(u)
        # U = t1 + a u - b v ; V = t2 + b u + a v   (unknowns t1, t2, a, b)
        a = np.vstack([np.column_stack([one, zero, u, -v]), np.column_stack([zero, one, v, u])])
        t1, t2, aa, bb = _lstsq(a, np.r_[ytr[:, 1] * c, ytr[:, 0]])
        return np.column_stack([t2 + bb * ut + aa * vt, (t1 + aa * ut - bb * vt) / c])
    deg = {"affine": 1, "poly2": 2, "poly3": 3}.get(method)
    if deg is not None:
        b = _lstsq(poly_terms(tr.Ptolemy_Lon, tr.Ptolemy_Lat, deg), ytr)
        return poly_terms(te.Ptolemy_Lon, te.Ptolemy_Lat, deg) @ b
    raise ValueError(f"unknown method {method}")


def gls_kriging_folds(df: pd.DataFrame, folds, bins, at: str = "site") -> np.ndarray:
    """Out-of-fold predictions of the GLS order-1 map + simple kriging (covariance per fold).

    ``at="site"`` krigs the held-out residual at the town's true site (oracle); ``at="pred"`` at
    its order-1 predicted position from the training fold (usable for a place of unknown site).
    """
    from src.paper.core import residuals_en
    from src.site_prior import to_km

    xy = site_km(df)
    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, 1)
    y = df[Y_COLS].to_numpy(float)
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    out = np.full_like(y, np.nan)
    for te in folds:
        te = np.asarray(te, int)
        tr = np.setdiff1d(np.arange(len(df)), te)
        b0 = _lstsq(xd[tr], y[tr])
        r = residuals_en(df.iloc[tr].reset_index(drop=True), xd[tr] @ b0)
        fit = fit_exponential(semivariogram(xy[tr], r, bins), float((r**2).sum(1).mean()))
        c = fit["partial_sill_km2"] * np.exp(-d / fit["range_km"])
        cov = c[np.ix_(tr, tr)] + fit["nugget_km2"] * np.eye(len(tr))
        ci = np.linalg.inv(cov)
        b = np.linalg.solve(xd[tr].T @ ci @ xd[tr], xd[tr].T @ ci @ y[tr])
        if at == "site":
            c_te = c[np.ix_(te, tr)]
        else:
            p0 = xd[te] @ b0
            loc = np.asarray(to_km(p0[:, 0], p0[:, 1]), float).reshape(-1, 2)
            dl = np.hypot(loc[:, None, 0] - xy[None, tr, 0], loc[:, None, 1] - xy[None, tr, 1])
            c_te = fit["partial_sill_km2"] * np.exp(-dl / fit["range_km"])
        out[te] = xd[te] @ b + c_te @ ci @ (y[tr] - xd[tr] @ b)
    _ = exp_model  # same covariance model as paper_spatial
    return out


def joint_bic(df: pd.DataFrame, method: str, cfg: dict) -> float:
    """BIC of the joint bivariate Gaussian model of the in-sample residuals (degrees)."""
    e = df[Y_COLS].to_numpy(float) - fit_predict(method, df, df, cfg)
    n = len(df)
    ll = -n / 2 * (np.log(np.linalg.det(e.T @ e / n)) + 2 * np.log(2 * np.pi) + 2)
    return float(-2 * ll + np.log(n) * (N_PARAMS[method] + 3))


def out_of_fold(df, method, folds, cfg, bins) -> np.ndarray:
    if method == "affine_kriging":
        return gls_kriging_folds(df, folds, bins, at="site")
    if method == "affine_kriging_pred":
        return gls_kriging_folds(df, folds, bins, at="pred")
    out = np.full((len(df), 2), np.nan)
    for te in folds:
        te = np.asarray(te, int)
        tr = np.setdiff1d(np.arange(len(df)), te)
        out[te] = fit_predict(method, df.iloc[tr], df.iloc[te], cfg)
    return out


def hotham_rows(df: pd.DataFrame, path: str | Path, cols: list[str]) -> tuple[list[dict], list]:
    h = pd.read_csv(path, dtype={"id": str})
    m = df.merge(h, left_on="catalogue_id", right_on="id", how="inner")
    rows = [
        {
            "method": f"hotham_{c.removesuffix('_km')}",
            "n": len(m),
            "median_km": float(m[c].median()),
            "mae_km": float(m[c].mean()),
        }
        for c in cols
    ]
    return rows, m.City.tolist()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--splits", default="outputs/paper/splits/splits.json")
    ap.add_argument("--hotham", default="data/hotham2026_places_hispania.csv")
    ap.add_argument("--output-dir", default="outputs/paper/compare")
    args = ap.parse_args(argv)
    p = load_params()
    cfg = p["paper"]["compare"]
    bins = p["paper"]["spatial_autocorr"]["bins_km"]
    df = pd.read_csv(args.data)
    sp = load_splits(args.splits)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, per_city, err = [], [], {}
    hot, hot_cities = hotham_rows(df, args.hotham, cfg["hotham_columns"])
    on_hot = df.City.isin(hot_cities).to_numpy()
    for m in cfg["methods"]:
        r = {"method": m, "n_params": N_PARAMS.get(m)}
        r["bic_joint"] = joint_bic(df, m, cfg) if m in N_PARAMS else None
        for split, folds in (
            ("loo", folds_of(sp, "loo")[0]),
            ("spatial", folds_of(sp, "spatial")[0]),
        ):
            pr = out_of_fold(df, m, folds, cfg, bins)
            e = error_km(df, pr)
            err[(m, split)] = e
            r[f"{split}_mae_km"] = float(e.mean())
            r[f"{split}_median_km"] = float(np.median(e))
            r[f"{split}_q90_km"] = float(np.quantile(e, 0.9))
            per_city.append(
                pd.DataFrame({"City": df.City, "method": m, "split": split, "error_km": e})
            )
        r["loo_median_km_hotham_towns"] = float(np.median(err[(m, "loo")][on_hot]))
        rows.append(r)
    table = pd.DataFrame(rows)
    ref = cfg["reference"]
    w = []
    for m in cfg["methods"]:
        if m == ref:
            continue
        for split in ("loo", "spatial"):
            dlt = err[(m, split)] - err[(ref, split)]
            w.append(
                {
                    "method": m,
                    "split": split,
                    "mean_diff_km": float(dlt.mean()),
                    "p": float(stats.wilcoxon(err[(m, split)], err[(ref, split)]).pvalue),
                }
            )
    wil = pd.DataFrame(w)
    wil["p_holm"] = holm(wil.p)
    table.to_csv(out / "table.csv", index=False)
    wil.to_csv(out / "wilcoxon.csv", index=False)
    pd.concat(per_city).to_csv(out / "per_city.csv", index=False)
    pd.DataFrame(hot).to_csv(out / "hotham.csv", index=False)
    write_json(
        {
            "by_method": {r["method"]: r for r in rows},
            "wilcoxon_vs_reference": wil.to_dict("records"),
            "reference": ref,
            "hotham": {"n_towns": int(on_hot.sum()), "rows": hot},
            "literal_mae_km": float(
                error_km(df, df[["Ptolemy_Lat", "Ptolemy_Lon"]].to_numpy(float)).mean()
            ),
        },
        out / "metrics.json",
    )
    print(table.round(1).to_string(index=False))
    print(wil.round(4).to_string(index=False))
    print(pd.DataFrame(hot).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
