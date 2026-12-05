"""
Stage ``aggregate``: collect every experiment cell, compare against the baseline and pick the
best method.

Inputs: ``<cv-dir>/loo/<data>/<model>/predictions.csv`` (and ``loo/raw``); leave-one-out is the
headline evaluation (a new city in an area with known cities). The spatial-block robustness
check reuses these functions in ``src/robustness.py``.
Outputs in ``--output-dir``:

* ``summary.csv``         - one row per cell x post-processing x evaluation set: MAE / median /
  p90 / RMSE / R² (lat, lon, 2-D km) / coverage / radii;
* ``paired_tests.csv``    - every cell vs the baseline on ``stats.eval_set``: mean and median
  difference per city, Wilcoxon signed-rank p, Holm-adjusted p, bootstrap 95 % CI;
* ``best.json``           - the baseline, the simple reference (``reference`` in params: one linear
  map + prior) and the best method = the cell with the lowest ``selection.metric`` under
  leave-one-out on E98 (post-processing included);
* ``metrics.json``        - baseline / reference / best numbers for ``dvc metrics show/diff``;
* ``error_cdf.csv``       - error distribution of baseline / reference / best (``dvc plots``);
* ``error_by_type.csv``   - leave-one-out error per place type (city, river mouth, cape, port)
  of baseline / reference / best on all places (needs ``--data``);
* ``results_E98.md``      - readable results table (+ the per-type table).

    python3 -m src.aggregate --cv-dir outputs/cv --output-dir outputs/reports
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.metrics import EVAL_SETS, eval_mask, repeat_metrics
from src.splits import SPLITS
from src.utils.io import write_json
from src.utils.params import load_params

KEY = ["split", "data", "model", "post"]


def load_predictions(cv_dir: str | Path) -> pd.DataFrame:
    files = sorted(Path(cv_dir).rglob("predictions.csv"))
    if not files:
        raise FileNotFoundError(f"no predictions.csv under {cv_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summary_table(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, g in preds.groupby(KEY, sort=False):
        for es in EVAL_SETS:
            sub = g[eval_mask(g, es)]
            if sub.empty:
                continue
            row = dict(zip(KEY, key, strict=True))
            row["eval_set"] = es
            row.update(repeat_metrics(sub))
            rows.append(row)
    return pd.DataFrame(rows)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def per_city(preds: pd.DataFrame, eval_set: str) -> pd.DataFrame:
    """Mean error of each city over repeats, one column per cell x post."""
    p = preds[eval_mask(preds, eval_set)]
    return p.pivot_table(index="City", columns=KEY, values="err_km", aggfunc="mean")


def paired(diff: np.ndarray, rng: np.random.Generator, n_boot: int) -> dict[str, float]:
    boot = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return {
        "delta_mean_km": float(diff.mean()),
        "delta_median_km": float(np.median(diff)),
        "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "wilcoxon_p": float(p),
        "share_cities_better": float((diff < 0).mean()),
    }


def paired_tests(preds: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Every fitted cell vs the baseline (same CV), paired per city, Holm within each CV."""
    st = params["stats"]
    base = st["baseline"]
    rng = np.random.default_rng(params["random_seed"])
    table = per_city(preds, st["eval_set"])
    rows = []
    for col in table.columns:
        split, data, model, post = col
        b = (split, base["data"], base["model"], base["post"])
        if data == "raw" or col == b or b not in table.columns:
            continue
        d = (table[col] - table[b]).dropna().to_numpy()
        rows.append({**dict(zip(KEY, col, strict=True)), **paired(d, rng, st["bootstrap"])})
    df = pd.DataFrame(rows)
    df["holm_p"] = df.groupby("split").wilcoxon_p.transform(lambda s: holm(s.to_numpy()))
    df["significant"] = df.holm_p < st["alpha"]
    return df


def select_best(summary: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    sel = params["selection"]
    core = summary[(summary.data != "raw") & (summary.eval_set == "E98")]
    cand = core[core.split == sel["split"]].sort_values(sel["metric"])
    key = {k: cand.iloc[0][k] for k in KEY[1:]}
    base, ref = params["stats"]["baseline"], params["reference"]
    return {
        "rule": f"lowest {sel['metric']} on E98 under leave-one-out among all cells",
        "best": key,
        "reference": dict(ref),
        "baseline": dict(base),
        "best_label": label(key),
        "reference_label": label(ref),
        "baseline_label": label(base),
    }


def label(key: dict[str, Any]) -> str:
    names = {"linear": "linear map", "province_pooled": "per-province maps"}
    data = {"d0_98": "98 cities", "d1_241": "241 places"}
    s = f"{names.get(key['model'], key['model'])}, {data.get(key['data'], key['data'])}"
    if key["post"] == "prior":
        s += " + terrain prior"
    return s


def pick(summary: pd.DataFrame, key: dict[str, Any], split: str, es: str = "E98") -> pd.Series:
    m = (summary.split == split) & (summary.eval_set == es)
    for k, v in key.items():
        m &= summary[k] == v
    return summary[m].iloc[0]


def dvc_metrics(summary: pd.DataFrame, best: dict[str, Any]) -> dict[str, Any]:
    cols = ["mae_km", "median_km", "p90_km", "r2_lat", "r2_lon", "r2_km", "coverage_90"]
    out = {}
    for name in ("baseline", "reference", "best"):
        r = pick(summary, best[name], SPLITS[0])
        out[name] = {c: round(float(r[c]), 4) for c in cols}
    return out


def error_cdf(preds: pd.DataFrame, best: dict[str, Any], split: str) -> pd.DataFrame:
    rows = []
    for name in ("baseline", "reference", "best"):
        key = best[name]
        m = (preds.split == split) & preds.is_original98.astype(bool)
        for k, v in key.items():
            m &= preds[k] == v
        e = np.sort(preds.loc[m, "err_km"].to_numpy())
        rows.append(
            pd.DataFrame({"method": name, "err_km": e, "cdf": np.arange(1, len(e) + 1) / len(e)})
        )
    return pd.concat(rows, ignore_index=True)


def error_by_type(preds: pd.DataFrame, places: pd.DataFrame, best: dict[str, Any]) -> pd.DataFrame:
    """Held-out error per ``place_type`` (all places) of baseline / reference / best."""
    types = places.set_index("City").place_type
    rows = []
    for name in ("baseline", "reference", "best"):
        m = preds.split == SPLITS[0]
        for k, v in best[name].items():
            m &= preds[k] == v
        g = preds[m].assign(place_type=lambda d: d.City.map(types))
        for t, h in g.groupby("place_type"):
            rows.append(
                {
                    "method": name,
                    "place_type": t,
                    "n": len(h),
                    "mae_km": float(h.err_km.mean()),
                    "median_km": float(h.err_km.median()),
                    "p90_km": float(h.err_km.quantile(0.9)),
                }
            )
    return pd.DataFrame(rows)


def type_markdown(by_type: pd.DataFrame) -> str:
    w = by_type.pivot_table(
        index="place_type", columns="method", values=["n", "mae_km", "median_km"]
    )
    lines = [
        "",
        "Leave-one-out error per place type, all places (for the baseline the added places are "
        "predicted by the 98-city map, never trained on).",
        "",
        "| place type | n | baseline MAE (median) | reference MAE (median) | best MAE (median) |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in w.index:
        cell = [
            f"{w.loc[t, ('mae_km', n)]:.1f} ({w.loc[t, ('median_km', n)]:.1f})"
            for n in ("baseline", "reference", "best")
        ]
        lines.append(f"| {t} | {int(w.loc[t, ('n', 'best')])} | " + " | ".join(cell) + " |")
    return "\n".join(lines) + "\n"


def results_markdown(summary: pd.DataFrame, tests: pd.DataFrame, best: dict[str, Any]) -> str:
    s = summary[summary.eval_set == "E98"]
    t = tests.set_index(KEY) if not tests.empty else None
    lines = [
        f"Leave-one-out (a new city in an area with known cities), 98 curated cities. "
        f"Baseline (B0): {best['baseline_label']}. Reference: {best['reference_label']}. "
        f"Best ({best['rule']}): {best['best_label']}.",
        "",
        "| data | model | post | MAE | median | p90 | R² lat | R² lon | R² km | Δ vs B0 | "
        "Holm p | |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in s.sort_values(["data", "model", "post"]).iterrows():
        k = tuple(r[c] for c in KEY)
        d, p = ("", "")
        if t is not None and k in t.index:
            hp = t.loc[k, "holm_p"]
            d, p = f"{t.loc[k, 'delta_mean_km']:+.1f}", "<0.001" if hp < 0.001 else f"{hp:.3f}"
        mark = {
            "baseline": "baseline",
            "reference": "reference",
            "best": "best",
        }
        tags = [v for n, v in mark.items() if k[1:] == tuple(best[n][c] for c in KEY[1:])]
        lines.append(
            f"| {r.data} | {r.model} | {r.post} | {r.mae_km:.1f} | "
            f"{r.median_km:.1f} | {r.p90_km:.1f} | {r.r2_lat:.3f} | {r.r2_lon:.3f} | "
            f"{r.r2_km:.3f} | {d} | {p} | {', '.join(tags)} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cv-dir", default="outputs/cv")
    parser.add_argument("--output-dir", default="outputs/reports")
    parser.add_argument("--data", default="outputs/data/places.csv")
    args = parser.parse_args(argv)
    params = load_params()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds = load_predictions(args.cv_dir)
    summary = summary_table(preds)
    tests = paired_tests(preds, params)
    best = select_best(summary, params)
    summary.to_csv(out / "summary.csv", index=False)
    tests.to_csv(out / "paired_tests.csv", index=False)
    write_json(best, out / "best.json")
    write_json(dvc_metrics(summary, best), out / "metrics.json")
    error_cdf(preds, best, params["selection"]["split"]).to_csv(out / "error_cdf.csv", index=False)
    md = results_markdown(summary, tests, best)
    if Path(args.data).exists():
        by_type = error_by_type(preds, pd.read_csv(args.data), best)
        by_type.to_csv(out / "error_by_type.csv", index=False)
        md += type_markdown(by_type)
    (out / "results_E98.md").write_text(md)
    print(f"best: {best['best_label']} ({best['rule']}); reference: {best['reference_label']}")


if __name__ == "__main__":
    main()
