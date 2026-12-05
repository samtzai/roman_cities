"""
Stage ``ellipse_report``: circles against ellipses, and the anisotropy of the residuals.

Inputs: ``<ellipses-dir>/<data>/<model>/predictions.csv`` (stage ``ellipses``), the circles of
``<cv-dir>/loo/<data>/<model>/predictions.csv`` and the raw Ptolemy errors ``loo/raw``.
Outputs in ``--output-dir``:

* ``comparison.csv``   - per cell x post-processing x variant x scale x evaluation set x level:
  empirical coverage of the circle and the ellipse, mean / median area (km2) and the area ratio
  ellipse / circle (ratio of means and median of the per-place ratios);
* ``by_province.csv``  - the same by province, for the reference and the best method;
* ``anisotropy.csv``   - leave-one-out residual vectors: second-moment eigenvalues, their ratio
  (bootstrap interval), orientation of the major axis (azimuth, deg from north), east / north
  RMS and standard deviation, bias; for every cell, per province for the best method and for the
  raw Ptolemy coordinates (as they are and once their mean offset is removed);
* ``metrics.json``     - headline numbers of the best / reference method and the decision rule
  (``ellipses.decision``): does the ellipse keep the coverage and cut the mean area?

    python3 -m src.ellipse_report --output-dir outputs/reports/ellipses
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.ellipses import ellipse_area, ellipse_axes, outer, residual_km
from src.metrics import EVAL_SETS, eval_mask
from src.utils.io import read_json, write_json
from src.utils.params import load_params

CELL = ["data", "model", "post"]


# ----------------------------------------------------------------------------- comparison
def circle_vs_ellipse(ell: pd.DataFrame, circ: pd.DataFrame, levels: list[int]) -> pd.DataFrame:
    """One row per place x post x variant x scale x level with both regions' hit and area."""
    cols = ["City", "post", "is_original98", "province", "err_km", "radius_80", "radius_90"]
    cols += ["radius_80_global", "radius_90_global"]
    m = ell.merge(circ[cols], on=["City", "post"], how="inner", validate="many_to_one")
    rows = []
    sig = m[["sxx", "sxy", "syy"]].to_numpy()
    for lv in levels:
        t = m[f"q_{lv}"].to_numpy() * np.where(m.adaptive, m.scale, 1.0)
        r_circle = np.where(m.adaptive, m[f"radius_{lv}"], m[f"radius_{lv}_global"])
        sub = m[["data", "model", "post", "City", "is_original98", "province", "variant"]].copy()
        sub["adaptive"] = m.adaptive
        sub["level"] = lv
        sub["hit_circle"] = m.err_km.to_numpy() <= r_circle
        sub["hit_ellipse"] = m.d_km.to_numpy() <= t
        sub["area_circle"] = np.pi * r_circle**2
        sub["area_ellipse"] = ellipse_area(sig, t)
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def ratio_interval(g: pd.DataFrame, n_boot: int, seed: int = 0) -> tuple[float, float]:
    """95 % bootstrap interval (over places) of mean area ellipse / mean area circle."""
    rng = np.random.default_rng(seed)
    e, c = g.area_ellipse.to_numpy(), g.area_circle.to_numpy()
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    r = e[idx].mean(axis=1) / c[idx].mean(axis=1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def _summ(g: pd.DataFrame, n_boot: int = 0) -> dict[str, float]:
    ratio = g.area_ellipse / g.area_circle
    lo, hi = ratio_interval(g, n_boot) if n_boot else (float("nan"), float("nan"))
    return {
        "area_ratio_lo": lo,
        "area_ratio_hi": hi,
        "n": len(g),
        "coverage_circle": float(g.hit_circle.mean()),
        "coverage_ellipse": float(g.hit_ellipse.mean()),
        "area_circle_mean": float(g.area_circle.mean()),
        "area_circle_median": float(g.area_circle.median()),
        "area_ellipse_mean": float(g.area_ellipse.mean()),
        "area_ellipse_median": float(g.area_ellipse.median()),
        "area_ratio_of_means": float(g.area_ellipse.mean() / g.area_circle.mean()),
        "area_ratio_median": float(ratio.median()),
    }


def comparison_table(per_place: pd.DataFrame, n_boot: int = 0) -> pd.DataFrame:
    rows = []
    keys = [*CELL, "variant", "adaptive", "level"]
    for key, g in per_place.groupby(keys, sort=False):
        for es in EVAL_SETS:
            sub = g[eval_mask(g, es)]
            if len(sub):
                rows.append(
                    {**dict(zip(keys, key, strict=True)), "eval_set": es, **_summ(sub, n_boot)}
                )
    return pd.DataFrame(rows)


def province_table(per_place: pd.DataFrame, cells: list[dict]) -> pd.DataFrame:
    rows = []
    for c in cells:
        g = per_place
        for k in CELL:
            g = g[g[k] == c[k]]
        for key, h in g.groupby(["variant", "adaptive", "level", "province"], sort=False):
            rows.append(
                {
                    "label": c["label"],
                    **dict(zip(["variant", "adaptive", "level", "province"], key, strict=True)),
                    **_summ(h),
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- anisotropy
def anisotropy(res: np.ndarray, centered: bool = False) -> dict[str, float]:
    """Shape of a cloud of residual vectors (east, north) in km."""
    res = np.asarray(res, float)
    mean = res.mean(axis=0)
    x = res - mean if centered else res
    s = outer(x).mean(axis=0, keepdims=True)
    major, minor, az = ellipse_axes(s)
    lam1, lam2 = float(major[0] ** 2), float(minor[0] ** 2)
    return {
        "n": len(res),
        "eig_major_km": float(major[0]),
        "eig_minor_km": float(minor[0]),
        "eigenvalue_ratio": lam1 / lam2 if lam2 > 0 else float("inf"),
        "axis_ratio": float(np.sqrt(lam1 / lam2)) if lam2 > 0 else float("inf"),
        "azimuth_major_deg": float(az[0]),
        "rms_east_km": float(np.sqrt(s[0, 0])),
        "rms_north_km": float(np.sqrt(s[0, 2])),
        "sd_east_km": float(res[:, 0].std(ddof=1)),
        "sd_north_km": float(res[:, 1].std(ddof=1)),
        "bias_east_km": float(mean[0]),
        "bias_north_km": float(mean[1]),
        "correlation": float(np.corrcoef(res.T)[0, 1]),
    }


def bootstrap_ratio(res: np.ndarray, centered: bool, n_boot: int, seed: int) -> tuple[float, float]:
    """95 % percentile interval of the eigenvalue ratio."""
    rng = np.random.default_rng(seed)
    vals = [
        anisotropy(res[rng.integers(0, len(res), len(res))], centered)["eigenvalue_ratio"]
        for _ in range(n_boot)
    ]
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def anisotropy_table(
    res_by_cell: dict[tuple, pd.DataFrame], raw: pd.DataFrame, best: dict, n_boot: int, seed: int
) -> pd.DataFrame:
    """Rows for the cells, the raw Ptolemy coordinates and the provinces of the best cell."""
    rows = []

    def add(label, sub, es, centered=False, province="all"):
        res = sub[["east_km", "north_km"]].to_numpy()
        lo, hi = bootstrap_ratio(res, centered, n_boot, seed)
        rows.append(
            {
                "label": label,
                "eval_set": es,
                "province": province,
                "centered": centered,
                **anisotropy(res, centered),
                "eigenvalue_ratio_lo": lo,
                "eigenvalue_ratio_hi": hi,
            }
        )

    for (data, model, post), g in res_by_cell.items():
        for es in ("E98", "Eall"):
            sub = g[eval_mask(g, es)]
            add(f"{data}/{model}/{post}", sub, es)
            if (data, model, post) == (best["data"], best["model"], best["post"]):
                for prov, h in sub.groupby("province"):
                    add(f"{data}/{model}/{post}", h, es, province=prov)
    vec = residual_km(raw.true_lat, raw.true_lon, raw.pred_lat, raw.pred_lon)
    raw = raw.assign(east_km=vec[:, 0], north_km=vec[:, 1])
    for es in ("E98", "Eall"):
        sub = raw[eval_mask(raw, es)]
        add("raw Ptolemy (as given)", sub, es, centered=False)
        add("raw Ptolemy (mean offset removed)", sub, es, centered=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- main
def decide(headline: pd.DataFrame, dec: dict) -> dict:
    """Decision rule on one row of the comparison table (the calculator's candidate)."""
    cov_ok = headline.coverage_ellipse >= headline.level / 100 - dec["coverage_tolerance"]
    cut = 1.0 - headline.area_ratio_of_means
    return {
        "ellipse_keeps_coverage": bool(cov_ok),
        "mean_area_reduction": float(cut),
        "ellipses_help": bool(cov_ok and cut >= dec["min_area_reduction"]),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ellipses-dir", default="outputs/ellipses")
    parser.add_argument("--cv-dir", default="outputs/cv")
    parser.add_argument("--best", default="outputs/reports/best.json")
    parser.add_argument("--output-dir", default="outputs/reports/ellipses")
    args = parser.parse_args(argv)
    params = load_params()
    cfg = params["ellipses"]
    levels = [int(round(100 * lv)) for lv in params["uncertainty"]["levels"]]
    best = read_json(args.best)

    ell = pd.concat(
        [pd.read_csv(f) for f in sorted(Path(args.ellipses_dir).rglob("predictions.csv"))],
        ignore_index=True,
    )
    circ = pd.concat(
        [
            pd.read_csv(f).assign(data=f.parent.parent.name, model=f.parent.name)
            for f in sorted((Path(args.cv_dir) / "loo").glob("d*/*/predictions.csv"))
        ],
        ignore_index=True,
    )
    per_place = pd.concat(
        [
            circle_vs_ellipse(
                e,
                circ[(circ.data == d) & (circ.model == m)].drop(columns=["data", "model"]),
                levels,
            )
            for (d, m), e in ell.groupby(["data", "model"])
        ],
        ignore_index=True,
    )
    comp = comparison_table(per_place, cfg["bootstrap"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    comp.to_csv(out / "comparison.csv", index=False)

    cells = [{**best["best"], "label": "best"}, {**best["reference"], "label": "reference"}]
    province_table(per_place, cells).to_csv(out / "by_province.csv", index=False)

    base = ell[(ell.variant == "global") & ell.adaptive]
    pred = circ[["data", "model", "post", "City", "is_original98", "province"]]
    res = {
        k: g.merge(
            pred[(pred.data == k[0]) & (pred.model == k[1]) & (pred.post == k[2])],
            on=["data", "model", "post", "City"],
        )
        for k, g in base.groupby(CELL)
    }
    raw = pd.read_csv(Path(args.cv_dir) / "loo" / "raw" / "predictions.csv")
    ani = anisotropy_table(res, raw, best["best"], cfg["bootstrap"], params["random_seed"])
    ani.to_csv(out / "anisotropy.csv", index=False)

    # decision rule on the best method, Eall, 90 % level, for every variant
    metrics: dict = {"decision_rule": cfg["decision"], "best": best["best"], "variants": {}}
    for adaptive in (True, False):
        for variant in cfg["variants"]:
            for lv in levels:
                row = comp[
                    (comp.data == best["best"]["data"])
                    & (comp.model == best["best"]["model"])
                    & (comp.post == best["best"]["post"])
                    & (comp.variant == variant)
                    & (comp.adaptive == adaptive)
                    & (comp.level == lv)
                    & (comp.eval_set == "Eall")
                ].iloc[0]
                key = f"{'adaptive' if adaptive else 'plain'}_{variant}_{lv}"
                metrics["variants"][key] = {
                    **row[
                        [
                            "coverage_circle",
                            "coverage_ellipse",
                            "area_circle_mean",
                            "area_ellipse_mean",
                            "area_ratio_of_means",
                        ]
                    ].to_dict(),
                    **decide(row, cfg["decision"]),
                }
    write_json(metrics, out / "metrics.json")
    print(comp[(comp.eval_set == "Eall") & (comp.level == 90)].round(3).to_string())


if __name__ == "__main__":
    main()
