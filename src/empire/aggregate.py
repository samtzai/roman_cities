"""
Stage ``empire_aggregate``: summary of the empire-wide experiments.

* ``summary.csv``       - overall metrics per cell (model x post-processing);
* ``by_region.csv``     - metrics per Ptolemaic region and cell, ``by_province.csv`` per province
  for the baseline, the reference and the best cell;
* ``paired_tests.csv``  - paired per-place Wilcoxon signed-rank test of every cell against the
  baseline, overall and per region (regions with enough places), Holm-corrected over the whole
  family of comparisons;
* ``best.json``         - baseline, simple reference and best cell (lowest leave-one-out MAE);
* ``error_by_type.csv`` - error by place type and by identification confidence;
* ``metrics.json``, ``error_cdf.csv`` (DVC), ``results_empire.md``.

Leave-one-out here measures a new place among known ones of the same region.

    python3 -m src.empire.aggregate --cv-dir outputs/empire/cv --output-dir outputs/empire/reports
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.empire.metrics import error_summary
from src.utils.io import write_json
from src.utils.params import load_params

KEY = ["model", "post"]


def load_predictions(cv_dir: str | Path) -> pd.DataFrame:
    """All ``predictions.csv`` below ``cv_dir`` (one directory per model)."""
    files = sorted(Path(cv_dir).glob("*/predictions.csv"))
    if not files:
        raise FileNotFoundError(f"no predictions.csv under {cv_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summary_table(preds: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {"model": m, "post": p, **error_summary(g, regions)}
        for (m, p), g in preds.groupby(KEY, sort=False)
    ]
    return pd.DataFrame(rows)


def by_region_table(preds: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (m, p, r), g in preds.groupby([*KEY, "region_id"], sort=False):
        rows.append(
            {
                "model": m,
                "post": p,
                "region_id": r,
                "region": g.region.iloc[0],
                **error_summary(g, regions[regions.region_id == r]),
            }
        )
    return pd.DataFrame(rows)


def by_province_table(preds: pd.DataFrame, cells: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for m, p in cells:
        sel = preds[(preds.model == m) & (preds.post == p)]
        for (r, prov), g in sel.groupby(["region_id", "province"]):
            rows.append(
                {"model": m, "post": p, "region_id": r, "province": prov, **error_summary(g)}
            )
    return pd.DataFrame(rows)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def paired_tests(preds: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Wilcoxon of every cell against the baseline cell, overall and per region; Holm over all."""
    base = cfg["stats"]["baseline"]
    b = preds[(preds.model == base["model"]) & (preds.post == base["post"])].set_index("City")
    rows = []
    for (m, p), g in preds.groupby(KEY, sort=False):
        if (m, p) == (base["model"], base["post"]):
            continue
        g = g.set_index("City").loc[b.index]
        scopes = [("empire", np.ones(len(g), bool))] + [
            (r, (g.region_id == r).to_numpy())
            for r in sorted(g.region_id.unique())
            if (g.region_id == r).sum() >= cfg["stats"]["min_region_test"]
        ]
        for scope, s in scopes:
            d = g.err_km.to_numpy()[s] - b.err_km.to_numpy()[s]
            p_val = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            rows.append(
                {
                    "model": m,
                    "post": p,
                    "scope": scope,
                    "n": int(s.sum()),
                    "delta_mean_km": float(d.mean()),
                    "delta_median_km": float(np.median(d)),
                    "share_improved": float((d < 0).mean()),
                    "p": p_val,
                }
            )
    t = pd.DataFrame(rows)
    t["holm_p"] = holm(t.p.to_numpy())
    t["significant"] = t.holm_p < cfg["stats"]["alpha"]
    return t


def select_best(summary: pd.DataFrame, cfg: dict) -> dict:
    """Baseline, simple reference and best cell (lowest ``selection.metric``)."""
    metric = cfg["selection"]["metric"]
    best = summary.loc[summary[metric].idxmin()]
    out = {
        "rule": f"lowest leave-one-out {metric} over all modelled places",
        "baseline": cfg["stats"]["baseline"],
        "reference": cfg["reference"],
        "best": {"model": best.model, "post": best.post},
    }
    for k in ("baseline", "reference", "best"):
        out[f"{k}_label"] = f"{out[k]['model']} / {out[k]['post']}"
    return out


def error_by_type(preds: pd.DataFrame, places: pd.DataFrame, best: dict) -> pd.DataFrame:
    """Mean / median error by place type and by identification confidence for three cells."""
    rows = []
    for name in ("baseline", "reference", "best"):
        c = best[name]
        g = preds[(preds.model == c["model"]) & (preds.post == c["post"])]
        for col, label in (("place_type", "place type"), ("identification", "identification")):
            for v, s in g.groupby(col):
                rows.append(
                    {
                        "cell": name,
                        "by": label,
                        "value": v,
                        "n": len(s),
                        "mae_km": float(s.err_km.mean()),
                        "median_km": float(s.err_km.median()),
                    }
                )
    return pd.DataFrame(rows)


def error_cdf(preds: pd.DataFrame, best: dict) -> pd.DataFrame:
    rows = []
    for name in ("baseline", "reference", "best"):
        c = best[name]
        e = np.sort(
            preds[(preds.model == c["model"]) & (preds.post == c["post"])].err_km.to_numpy()
        )
        rows.append(
            pd.DataFrame({"cell": name, "err_km": e, "cdf": np.arange(1, len(e) + 1) / len(e)})
        )
    return pd.concat(rows, ignore_index=True)


def results_markdown(summary: pd.DataFrame, tests: pd.DataFrame, best: dict) -> str:
    t = tests[tests.scope == "empire"].set_index(KEY)
    lines = [
        "| Model | Post | Mean (km) | Median | p90 | R² (km) | Δ mean vs baseline | Holm p | |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in summary.itertuples():
        k = (r.model, r.post)
        d, p = ("", "")
        if k in t.index:
            hp = t.loc[k, "holm_p"]
            d, p = f"{t.loc[k, 'delta_mean_km']:+.1f}", "<0.001" if hp < 0.001 else f"{hp:.3f}"
        tags = [
            n
            for n in ("baseline", "reference", "best")
            if best[n] == {"model": r.model, "post": r.post}
        ]
        lines.append(
            f"| {r.model} | {r.post} | {r.mae_km:.1f} | {r.median_km:.1f} | {r.p90_km:.1f} | "
            f"{r.r2_km:.3f} | {d} | {p} | {', '.join(tags)} |"
        )
    return "\n".join(lines) + "\n"


def region_markdown(by_region: pd.DataFrame, best: dict) -> str:
    """Mean error per region: baseline, one map per region (no prior) and the best cell."""
    cells = {
        "baseline (one empire map)": best["baseline"],
        "one map per region": {"model": "region", "post": "none"},
        "best": best["best"],
    }
    cols = {}
    for n, c in cells.items():
        g = by_region[(by_region.model == c["model"]) & (by_region.post == c["post"])]
        cols[n] = g.set_index("region")
    n_places = cols["baseline (one empire map)"].n
    lines = [
        "| Region | n | " + " | ".join(f"{n} (km)" for n in cells) + " | best vs baseline |",
        "|---|---:|" + "---:|" * (len(cells) + 1),
    ]
    for r in n_places.sort_values(ascending=False).index:
        v = [cols[n].loc[r, "mae_km"] for n in cells]
        lines.append(
            f"| {r} | {int(n_places[r])} | "
            + " | ".join(f"{x:.1f}" for x in v)
            + f" | {100 * (1 - v[-1] / v[0]):.0f} % |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cv-dir", default="outputs/empire/cv")
    parser.add_argument("--output-dir", default="outputs/empire/reports")
    parser.add_argument("--data", default="outputs/empire/data/places.csv")
    parser.add_argument("--regions", default="outputs/empire/data/regions.csv")
    args = parser.parse_args(argv)
    cfg = load_params()["empire"]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds, regions = load_predictions(args.cv_dir), pd.read_csv(args.regions)
    summary = summary_table(preds, regions)
    tests = paired_tests(preds, cfg)
    best = select_best(summary, cfg)
    by_region = by_region_table(preds, regions)
    cells = [(best[n]["model"], best[n]["post"]) for n in ("baseline", "reference", "best")]
    summary.to_csv(out / "summary.csv", index=False)
    by_region.to_csv(out / "by_region.csv", index=False)
    by_province_table(preds, sorted(set(cells))).to_csv(out / "by_province.csv", index=False)
    tests.to_csv(out / "paired_tests.csv", index=False)
    error_by_type(preds, pd.read_csv(args.data), best).to_csv(
        out / "error_by_type.csv", index=False
    )
    error_cdf(preds, best).to_csv(out / "error_cdf.csv", index=False)
    write_json(best, out / "best.json")
    s = summary.set_index(KEY)
    bm, rm, mm = (s.loc[tuple(best[n].values())] for n in ("baseline", "reference", "best"))
    write_json(
        {
            "n_places": int(bm.n),
            "baseline_mae_km": bm.mae_km,
            "reference_mae_km": rm.mae_km,
            "best_mae_km": mm.mae_km,
            "best_median_km": mm.median_km,
            "best_r2_km": mm.r2_km,
            "best_gain_pct": 100 * (1 - mm.mae_km / bm.mae_km),
            "best_coverage_90": mm.coverage_90,
            "best": best["best_label"],
        },
        out / "metrics.json",
    )
    (out / "results_empire.md").write_text(
        results_markdown(summary, tests, best) + "\n" + region_markdown(by_region, best)
    )
    print(f"best: {best['best_label']}; reference: {best['reference_label']}")


if __name__ == "__main__":
    main()
