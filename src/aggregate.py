"""
Stage ``aggregate``: collect every experiment cell, compare against the baseline and pick the
best method.

Inputs: ``<cv-dir>/<split>/<data>/<model>/<cleaning>/predictions.csv`` (and ``<split>/raw``).
Outputs in ``--output-dir``:

* ``summary.csv``         - one row per cell x post-processing x evaluation set: MAE / median /
  p90 / RMSE / R² (lat, lon, 2-D km) / coverage / radii, averaged over repeats;
* ``paired_tests.csv``    - every cell vs the baseline on ``stats.eval_set`` (same CV): mean and
  median difference per city (error averaged over repeats first, so repeats are not counted as
  independent), Wilcoxon signed-rank p, Holm-adjusted p within each CV, bootstrap 95 % CI;
* ``cleaning_effect.csv`` - each cleaning vs no cleaning for the same data/model/post/CV;
* ``best.json``           - the best core cell (lowest ``selection.metric`` under
  ``selection.split`` on E98, post-processing included) and the baseline;
* ``metrics.json``        - baseline and best numbers for ``dvc metrics show/diff``;
* ``error_cdf.csv``       - error distribution of raw / baseline / best (``dvc plots``);
* ``results_E98.md``      - readable results table.

    python3 -m src.aggregate --cv-dir outputs/cv --output-dir outputs/reports
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.metrics import EVAL_SETS, eval_mask, repeat_metrics
from src.utils.io import write_json
from src.utils.params import load_params

KEY = ["split", "data", "model", "cleaning", "post"]
GROUPS = ("experiments", "ablation_cleaning", "ablation_edition")


def load_predictions(cv_dir: str | Path) -> pd.DataFrame:
    files = sorted(Path(cv_dir).rglob("predictions.csv"))
    if not files:
        raise FileNotFoundError(f"no predictions.csv under {cv_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def cell_groups(params: dict[str, Any]) -> dict[tuple, str]:
    """(split, data, model, cleaning) -> experiment group name (core or ablation)."""
    out = {}
    for group in GROUPS:
        g = params[group]
        for split, data, model, cleaning in product(
            g["split"], g["data"], g["model"], g["cleaning"]
        ):
            out.setdefault((split, data, model, cleaning), group)
    return out


def summary_table(preds: pd.DataFrame, groups: dict[tuple, str]) -> pd.DataFrame:
    rows = []
    for key, g in preds.groupby(KEY, sort=False):
        for es in EVAL_SETS:
            sub = g[eval_mask(g, es)]
            if sub.empty:
                continue
            row = dict(zip(KEY, key, strict=True))
            row["eval_set"] = es
            row["group"] = "raw" if row["data"] == "raw" else groups.get(key[:4], "other")
            row.update(repeat_metrics(sub))
            if "n_removed" in sub:
                row["removed_per_fold"] = float(
                    sub.groupby(["repeat", "fold"]).n_removed.first().mean()
                )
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


def paired_tests(preds, params, groups) -> tuple[pd.DataFrame, pd.DataFrame]:
    st = params["stats"]
    base = st["baseline"]
    rng = np.random.default_rng(params["random_seed"])
    table = per_city(preds, st["eval_set"])
    tests, clean = [], []
    for col in table.columns:
        split, data, model, cleaning, post = col
        if data == "raw":
            continue
        b = (split, base["data"], base["model"], base["cleaning"], base["post"])
        if col != b and b in table.columns:
            d = (table[col] - table[b]).dropna().to_numpy()
            row = dict(zip(KEY, col, strict=True), group=groups.get(col[:4], "other"))
            row.update(paired(d, rng, st["bootstrap"]))
            tests.append(row)
        ref = (split, data, model, "none", post)
        if cleaning != "none" and ref in table.columns:
            d = (table[col] - table[ref]).dropna().to_numpy()
            row = dict(zip(KEY, col, strict=True))
            row.update(paired(d, rng, st["bootstrap"]))
            clean.append(row)
    out = []
    for df in (pd.DataFrame(tests), pd.DataFrame(clean)):
        if not df.empty:
            df["holm_p"] = df.groupby("split").wilcoxon_p.transform(lambda s: holm(s.to_numpy()))
            df["significant"] = df.holm_p < st["alpha"]
        out.append(df)
    return out[0], out[1]


def select_best(summary: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    sel = params["selection"]
    core = summary[(summary.group == "experiments") & (summary.eval_set == "E98")]
    cand = core[core.split == sel["split"]].sort_values(sel["metric"])
    best = cand.iloc[0]
    key = {k: best[k] for k in KEY[1:]}
    base = params["stats"]["baseline"]
    return {
        "rule": f"lowest {sel['metric']} on E98 under {sel['split']} CV among the core cells",
        "best": key,
        "baseline": dict(base),
        "best_label": label(key),
        "baseline_label": label(base),
    }


def label(key: dict[str, Any]) -> str:
    names = {
        "linear": "linear map",
        "province": "per-province maps",
        "province_pooled": "per-province maps (pooled)",
    }
    data = {"d0_98": "98 cities", "d1_241": "241 places", "d1_241_xi": "241 places (Xi)"}
    s = f"{names.get(key['model'], key['model'])}, {data.get(key['data'], key['data'])}"
    if key["cleaning"] != "none":
        s += f", cleaning {key['cleaning']}"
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
    for name in ("baseline", "best"):
        out[name] = {}
        for split in ("random", "spatial"):
            r = pick(summary, best[name], split)
            out[name][split] = {c: round(float(r[c]), 4) for c in cols}
    return out


def error_cdf(preds: pd.DataFrame, best: dict[str, Any], split: str) -> pd.DataFrame:
    rows = []
    keys = {"baseline": best["baseline"], "best": best["best"]}
    for name, key in keys.items():
        m = (preds.split == split) & preds.is_original98.astype(bool)
        for k, v in key.items():
            m &= preds[k] == v
        e = np.sort(preds.loc[m, "err_km"].to_numpy())
        rows.append(
            pd.DataFrame({"method": name, "err_km": e, "cdf": np.arange(1, len(e) + 1) / len(e)})
        )
    return pd.concat(rows, ignore_index=True)


def results_markdown(summary: pd.DataFrame, tests: pd.DataFrame) -> str:
    s = summary[(summary.eval_set == "E98") & (summary.group.isin(["experiments", "raw"]))]
    t = tests.set_index(KEY) if not tests.empty else None
    lines = [
        "| CV | data | model | cleaning | post | MAE | median | p90 | R² lat | R² lon | R² km | "
        "Δ vs B0 | Holm p |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in s.sort_values(["split", "group", "data", "model", "cleaning", "post"]).iterrows():
        k = tuple(r[c] for c in KEY)
        d, p = ("", "")
        if t is not None and k in t.index:
            d, p = f"{t.loc[k, 'delta_mean_km']:+.1f}", f"{t.loc[k, 'holm_p']:.3f}"
        lines.append(
            f"| {r.split} | {r.data} | {r.model} | {r.cleaning} | {r.post} | {r.mae_km:.1f} | "
            f"{r.median_km:.1f} | {r.p90_km:.1f} | {r.r2_lat:.3f} | {r.r2_lon:.3f} | "
            f"{r.r2_km:.3f} | {d} | {p} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cv-dir", default="outputs/cv")
    parser.add_argument("--output-dir", default="outputs/reports")
    args = parser.parse_args(argv)
    params = load_params()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds = load_predictions(args.cv_dir)
    groups = cell_groups(params)
    summary = summary_table(preds, groups)
    tests, clean = paired_tests(preds, params, groups)
    best = select_best(summary, params)
    summary.to_csv(out / "summary.csv", index=False)
    tests.to_csv(out / "paired_tests.csv", index=False)
    clean.to_csv(out / "cleaning_effect.csv", index=False)
    write_json(best, out / "best.json")
    write_json(dvc_metrics(summary, best), out / "metrics.json")
    error_cdf(preds, best, params["selection"]["split"]).to_csv(out / "error_cdf.csv", index=False)
    (out / "results_E98.md").write_text(results_markdown(summary, tests))
    print(f"best: {best['best_label']} ({best['rule']})")


if __name__ == "__main__":
    main()
