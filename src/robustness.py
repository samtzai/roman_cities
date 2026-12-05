"""
Stage ``robustness_spatial``: the experiment matrix under spatial-block CV, next to leave-one-out.

Robustness only. Leave-one-out stays the headline evaluation (best method, figures, final
model); this stage asks how the same eight methods behave when a whole block of ~150 km
(``cv.spatial.n_blocks`` k-means blocks of the real sites, ``src/splits.py``) has no known
place: every cell vs the baseline, paired per city on ``stats.eval_set``, Wilcoxon signed-rank
with Holm over the cells, bootstrap 95 % CI (``src/aggregate.py``).

Outputs in ``--output-dir``:

* ``summary.csv``            - one row per cell x post-processing x evaluation set;
* ``paired_tests.csv``       - every cell vs the baseline (Δ mean / median, CI, p, Holm p);
* ``metrics.json``           - per cell on E98: spatial and leave-one-out MAE, Δ vs baseline,
  Holm p, 90 % coverage, plus the block sizes and distances to the nearest training place;
* ``results_spatial_E98.md`` - readable table.

    python3 -m src.robustness --cv-dir outputs/cv_spatial --splits outputs/splits/spatial.json \\
        --loo-summary outputs/reports/summary.csv --output-dir outputs/reports/spatial
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.aggregate import KEY, label, load_predictions, paired_tests, select_best, summary_table
from src.metrics import haversine_km
from src.utils.io import read_json, write_json
from src.utils.params import load_params


def nearest_known_km(places: pd.DataFrame, block: np.ndarray | None) -> np.ndarray:
    """Distance (km) of every place to the nearest other place it could be trained on.

    ``block=None``: leave-one-out (any other place); otherwise only places of other blocks.
    """
    lat, lon = places.Modern_Lat.to_numpy(float), places.Modern_Lon.to_numpy(float)
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    np.fill_diagonal(d, np.inf)
    if block is not None:
        d[block[:, None] == block[None, :]] = np.inf
    return d.min(axis=1)


def block_stats(splits: dict, places: pd.DataFrame) -> dict[str, Any]:
    block = np.asarray(splits["block"])
    sizes = np.bincount(block)
    orig = places.is_original98.astype(bool).to_numpy()
    loo, sp = nearest_known_km(places, None), nearest_known_km(places, block)
    return {
        "n_blocks": int(len(sizes)),
        "block_size_min": int(sizes.min()),
        "block_size_median": float(np.median(sizes)),
        "block_size_max": int(sizes.max()),
        "nearest_known_km_loo_E98_median": round(float(np.median(loo[orig])), 2),
        "nearest_known_km_spatial_E98_median": round(float(np.median(sp[orig])), 2),
    }


def cell_metrics(
    summary: pd.DataFrame, loo: pd.DataFrame, tests: pd.DataFrame
) -> dict[str, dict[str, float]]:
    s = summary[(summary.eval_set == "E98") & (summary.data != "raw")]
    lo = loo[(loo.eval_set == "E98") & (loo.split == "loo")].set_index(KEY[1:])
    t = tests.set_index(KEY) if not tests.empty else None
    out = {}
    for _, r in s.iterrows():
        k = tuple(r[c] for c in KEY)
        row = {
            "mae_km": round(float(r.mae_km), 4),
            "median_km": round(float(r.median_km), 4),
            "p90_km": round(float(r.p90_km), 4),
            "r2_km": round(float(r.r2_km), 4),
            "coverage_90": round(float(r.coverage_90), 4),
            "loo_mae_km": round(float(lo.loc[k[1:], "mae_km"]), 4) if k[1:] in lo.index else None,
        }
        if t is not None and k in t.index:
            row["delta_mean_km"] = round(float(t.loc[k, "delta_mean_km"]), 4)
            row["ci95_low"] = round(float(t.loc[k, "ci95_low"]), 4)
            row["ci95_high"] = round(float(t.loc[k, "ci95_high"]), 4)
            row["holm_p"] = round(float(t.loc[k, "holm_p"]), 6)
        out["/".join(k[1:])] = row
    return out


def results_markdown(
    cells: dict[str, dict[str, float]], best: dict[str, Any], blocks: dict[str, Any]
) -> str:
    lines = [
        f"Spatial-block CV (robustness only): {blocks['n_blocks']} k-means blocks of the real "
        f"sites ({blocks['block_size_min']}-{blocks['block_size_max']} places, median "
        f"{blocks['block_size_median']:.0f}), each held out once; 98 curated cities (E98). "
        f"Median distance from a city to the nearest other place of the 241 outside its block: "
        f"{blocks['nearest_known_km_spatial_E98_median']:.1f} km (leave-one-out: "
        f"{blocks['nearest_known_km_loo_E98_median']:.1f} km). Baseline (B0): "
        f"{best['baseline_label']}; Δ and Holm p vs B0 under the same CV. Tags (baseline, "
        f"reference, best) are those of leave-one-out.",
        "",
        "| data | model | post | LOO MAE | spatial MAE | median | p90 | R² km | cov 90 | "
        "Δ vs B0 [95 % CI] | Holm p | |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in sorted(cells.items()):
        data, model, post = name.split("/")
        d, p = "", ""
        if "holm_p" in r:
            d = f"{r['delta_mean_km']:+.1f} [{r['ci95_low']:+.1f}, {r['ci95_high']:+.1f}]"
            p = "<0.001" if r["holm_p"] < 0.001 else f"{r['holm_p']:.3f}"
        key = (data, model, post)
        tags = [n for n in ("baseline", "reference", "best") if key == _key(best[n])]
        loo = "" if r["loo_mae_km"] is None else f"{r['loo_mae_km']:.1f}"
        lines.append(
            f"| {data} | {model} | {post} | {loo} | {r['mae_km']:.1f} | {r['median_km']:.1f} | "
            f"{r['p90_km']:.1f} | {r['r2_km']:.3f} | {r['coverage_90']:.2f} | {d} | {p} | "
            f"{', '.join(tags)} |"
        )
    return "\n".join(lines) + "\n"


def _key(k: dict[str, Any]) -> tuple[str, str, str]:
    return (k["data"], k["model"], k["post"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cv-dir", default="outputs/cv_spatial")
    parser.add_argument("--splits", default="outputs/splits/spatial.json")
    parser.add_argument("--loo-summary", default="outputs/reports/summary.csv")
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--output-dir", default="outputs/reports/spatial")
    args = parser.parse_args(argv)
    params = load_params()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds = load_predictions(args.cv_dir)
    summary = summary_table(preds)
    tests = paired_tests(preds, params)
    loo = pd.read_csv(args.loo_summary)
    best = select_best(loo, params)
    cells = cell_metrics(summary, loo, tests)
    blocks = block_stats(read_json(args.splits), pd.read_csv(args.data))
    summary.to_csv(out / "summary.csv", index=False)
    tests.to_csv(out / "paired_tests.csv", index=False)
    write_json({"blocks": blocks, "cells": cells}, out / "metrics.json")
    (out / "results_spatial_E98.md").write_text(results_markdown(cells, best, blocks))
    b = cells["/".join(_key(best["baseline"]))]["mae_km"]
    print(f"spatial-block CV: baseline ({label(best['baseline'])}) MAE {b:.1f} km")


if __name__ == "__main__":
    main()
