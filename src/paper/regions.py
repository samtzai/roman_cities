"""
Stage ``paper_regions``: the 90 % conformal region and the calibration of the ellipse.

Split-free (leave-one-out, "jackknife+"-style nested) conformal prediction: for every city held
out, the map is refitted on the other 97 and, *inside* those 97, every city is held out again to
obtain 97 calibration residual vectors. The score of a residual ``r`` is its Mahalanobis distance
under a shape Σ estimated from the calibration residuals: ``global`` (one Σ), ``local`` (the
``k_local`` calibration cities nearest to the prediction, shrunk to the global Σ with ``kappa``)
or ``circle`` (Σ = I, the plain distance in km). The radius is the ``ceil((m + 1) level)``-th
smallest score; the held-out city is covered when its own score is below it. Coverage is
guaranteed at ``level`` (``levels`` gives the calibration curve) whatever the error law.

For comparison: the Gaussian ellipse (Σ / (m - p), ``χ²₂`` radius) and the Student/F ellipse
(``2 (m - p) / (m - p - 1) F₂,ₘ₋ₚ₋₁`` radius with the ``1 + h0`` term), and the same conformal
region under spatial-block cross-validation.

    python3 -m src.paper.regions --data outputs/paper/data/places98.csv \\
        --splits outputs/paper/splits/splits.json --output-dir outputs/paper/regions
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.paper.core import conformal_quantile, poly_terms, residuals_en, wilson
from src.paper.ellipses_cov import km_xy, local_cov
from src.paper.splits import folds_of, load_splits
from src.utils.io import write_json
from src.utils.params import load_params

Y_COLS = ["Modern_Lat", "Modern_Lon"]


def _score(r: np.ndarray, cov: np.ndarray) -> float:
    return float(np.sqrt(r @ np.linalg.solve(cov, r)))


def loo_residuals(xd, y, df, idx):
    """Leave-one-out residuals (east, north km) and predictions inside the index set ``idx``."""
    r, pr = np.zeros((len(idx), 2)), np.zeros((len(idx), 2))
    for j, i in enumerate(idx):
        tr = np.delete(idx, j)
        b = np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
        pr[j] = xd[i] @ b
        r[j] = residuals_en(df.iloc[[i]], pr[j][None])[0]
    return r, pr


def nested_scores(df: pd.DataFrame, degree: int, folds, cfg: dict) -> pd.DataFrame:
    """For every test city: its score and the calibration scores under each shape."""
    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, degree)
    y = df[Y_COLS].to_numpy(float)
    n, p = xd.shape
    rows = []
    for te in folds:
        tr = np.setdiff1d(np.arange(n), te)
        rc, pc = loo_residuals(xd, y, df, tr)
        xy_c = km_xy(pc[:, 0], pc[:, 1])
        s_g = rc.T @ rc / len(rc)
        cal = {"global": [_score(v, s_g) for v in rc], "circle": list(np.hypot(*rc.T))}
        loc = []
        for j in range(len(rc)):
            o = np.delete(np.arange(len(rc)), j)
            s_o = rc[o].T @ rc[o] / len(o)
            loc.append(
                _score(rc[j], local_cov(rc[o], xy_c[o], xy_c[j], cfg["k_local"], s_o, cfg["kappa"]))
            )
        cal["local"] = loc
        b = np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
        r_in = residuals_en(df.iloc[tr], xd[tr] @ b)
        s_fit = r_in.T @ r_in / (len(tr) - p)
        xtx = np.linalg.pinv(xd[tr].T @ xd[tr])
        for i in te:
            pred = xd[i] @ b
            r0 = residuals_en(df.iloc[[i]], pred[None])[0]
            h0 = float(xd[i] @ xtx @ xd[i])
            s_l = local_cov(
                rc, xy_c, km_xy([pred[0]], [pred[1]])[0], cfg["k_local"], s_g, cfg["kappa"]
            )
            rows.append(
                {
                    "City": df.City.iloc[i],
                    "degree": degree,
                    "n_cal": len(tr),
                    "s_global": _score(r0, s_g),
                    "s_circle": float(np.hypot(*r0)),
                    "s_local": _score(r0, s_l),
                    "s_gauss": _score(r0, s_fit),
                    "s_gauss_h0": _score(r0, s_fit * (1 + h0)),
                    "dof": len(tr) - p,
                    "cal_global": cal["global"],
                    "cal_circle": cal["circle"],
                    "cal_local": cal["local"],
                }
            )
    return pd.DataFrame(rows)


def coverage_table(sc: pd.DataFrame, levels, split: str) -> pd.DataFrame:
    rows = []
    for lev in levels:
        cov = {}
        for shape in ("global", "local", "circle"):
            q = np.array([conformal_quantile(np.asarray(c), lev) for c in sc[f"cal_{shape}"]])
            cov[f"conformal_{shape}"] = sc[f"s_{shape}"].to_numpy() <= q
            if shape == "circle":
                cov["circle_radius_km_median"] = float(np.median(q))
            else:
                cov[f"q_{shape}_median"] = float(np.median(q))
        cov["gaussian"] = sc.s_gauss.to_numpy() <= np.sqrt(stats.chi2.ppf(lev, 2))
        m = sc.dof.to_numpy()
        f = np.sqrt(2 * m / (m - 1) * stats.f.ppf(lev, 2, m - 1))
        cov["student_h0"] = sc.s_gauss_h0.to_numpy() <= f
        for k, v in cov.items():
            if isinstance(v, float):
                continue
            n_in = int(v.sum())
            lo, hi = wilson(n_in, len(v))
            rows.append(
                {
                    "split": split,
                    "degree": int(sc.degree.iloc[0]),
                    "level": lev,
                    "region": k,
                    "observed": n_in / len(v),
                    "n_in": n_in,
                    "n": len(v),
                    "lo": lo,
                    "hi": hi,
                    "radius": cov.get(f"q_{k.split('_')[-1]}_median", np.nan)
                    if k.startswith("conformal") and k != "conformal_circle"
                    else (cov["circle_radius_km_median"] if k == "conformal_circle" else np.nan),
                }
            )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--splits", default="outputs/paper/splits/splits.json")
    ap.add_argument("--output-dir", default="outputs/paper/regions")
    args = ap.parse_args(argv)
    p = load_params()
    cfg = p["paper"]["regions"]
    df = pd.read_csv(args.data)
    sp = load_splits(args.splits)
    levels = sorted({round(float(x), 3) for x in np.arange(*cfg["curve"])} | {cfg["level"]})
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    tabs, per_city = [], []
    for d in cfg["degrees"]:
        for split in ("loo", "spatial"):
            sc = nested_scores(df, d, folds_of(sp, split)[0], cfg)
            tabs.append(coverage_table(sc, levels, split))
            if split == "loo":
                q = [conformal_quantile(np.asarray(c), cfg["level"]) for c in sc.cal_local]
                per_city.append(
                    sc[["City", "degree", "s_global", "s_local", "s_circle"]].assign(
                        q_local=q, inside=sc.s_local.to_numpy() <= q
                    )
                )
    tab = pd.concat(tabs, ignore_index=True)
    pcs = pd.concat(per_city, ignore_index=True)
    tab.to_csv(out / "coverage.csv", index=False)
    pcs.to_csv(out / "per_city.csv", index=False)
    main_ = tab[np.isclose(tab.level, cfg["level"])]
    outside = pcs[(pcs.degree == 1) & ~pcs.inside].City.tolist()
    recs = main_.astype(object).where(main_.notna(), None).to_dict("records")
    write_json(
        {"level": cfg["level"], "at_level": recs, "outside_local_deg1": outside},
        out / "metrics.json",
    )
    print(main_.round(3).to_string(index=False))
    print("outside (order 1, local):", outside)


if __name__ == "__main__":
    main()
