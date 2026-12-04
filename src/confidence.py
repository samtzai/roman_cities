"""
Stage ``confidence``: does the per-city confidence match reality?

For every held-out place the ``cv`` stage predicted 80 / 90 % radii (``src/uncertainty.py``,
calibrated on training folds only) and a confidence level (``alta`` / ``media`` / ``baja``).
This stage checks them against the real sites:

* ``city_confidence.csv`` - recommended method, ``figures.confidence_split`` CV (first repeat):
  one row per place with prediction, real site, error, radii, inside flags, confidence level, the
  share of the 5 repeats in which the real site fell inside, and the ``suspect`` flag of the
  data-quality review (``src/suspects.py``);
* ``calibration.csv``     - every cell x CV x post: coverage at 80 / 90 % (adaptive and plain
  conformal), mean radius, Spearman correlation radius vs error, mean error per level;
* ``reliability.csv``     - nominal vs empirical coverage (5-95 %) of baseline and recommended;
* ``metrics.json``        - coverage and correlation of the recommended method (``dvc metrics``).

    python3 -m src.confidence --cv-dir outputs/cv --reports outputs/reports \\
        --output-dir outputs/reports/confidence
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.aggregate import KEY, load_predictions
from src.metrics import eval_mask
from src.utils.io import read_json, write_json
from src.utils.params import load_params

NOMINAL = np.round(np.arange(0.05, 0.951, 0.05), 2)


def select(preds: pd.DataFrame, key: dict[str, Any], split: str | None = None) -> pd.DataFrame:
    m = np.ones(len(preds), bool)
    for k, v in key.items():
        m &= (preds[k] == v).to_numpy()
    if split is not None:
        m &= (preds.split == split).to_numpy()
    return preds[m]


def _rho(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(spearmanr(a, b).statistic) if np.unique(a).size > 1 else 0.0


def calibration_row(g: pd.DataFrame) -> dict[str, float]:
    """Coverage and ranking quality of the radii in one predictions table."""
    row = {
        "n": len(g),
        "coverage_80": float(g.inside_80.mean()),
        "coverage_90": float(g.inside_90.mean()),
        "coverage_90_global": float(g.inside_90_global.mean()),
        "radius_80_km": float(g.radius_80.mean()),
        "radius_90_km": float(g.radius_90.mean()),
        "radius_90_global_km": float(g.radius_90_global.mean()),
        "spearman_radius_error": _rho(g.radius_90, g.err_km),
    }
    for lvl in ("alta", "media", "baja"):
        s = g[g.confidence_level == lvl]
        row[f"share_{lvl}"] = len(s) / len(g)
        row[f"mae_{lvl}_km"] = float(s.err_km.mean()) if len(s) else np.nan
        row[f"coverage_90_{lvl}"] = float(s.inside_90.mean()) if len(s) else np.nan
    return row


def calibration_table(preds: pd.DataFrame, eval_sets=("E98", "Eall")) -> pd.DataFrame:
    rows = []
    p = preds[preds.data != "raw"]
    for key, g in p.groupby(KEY, sort=False):
        for es in eval_sets:
            sub = g[eval_mask(g, es)]
            rows.append(
                {**dict(zip(KEY, key, strict=True)), "eval_set": es, **calibration_row(sub)}
            )
    return pd.DataFrame(rows)


def reliability(preds: pd.DataFrame, keys: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for name, key in keys.items():
        for split, g in select(preds, key).groupby("split"):
            pit = g.pit.to_numpy()
            for a in NOMINAL:
                rows.append(
                    {
                        "method": name,
                        "split": split,
                        "nominal": a,
                        "empirical": float((pit < a).mean()),
                    }
                )
    return pd.DataFrame(rows)


def city_table(best: pd.DataFrame, suspects: pd.DataFrame, split: str) -> pd.DataFrame:
    g = best[best.split == split]
    first = g[g.repeat == g.repeat.min()].copy()
    rates = g.groupby("City")[["inside_80", "inside_90"]].mean().add_suffix("_rate")
    out = first.merge(rates, left_on="City", right_index=True)
    sus = suspects.set_index("City")
    out["suspect"] = out.City.map(sus.suspect).fillna(False).astype(bool)
    out["suspect_z"] = out.City.map(sus.z)
    cols = [
        "City",
        "province",
        "is_original98",
        "identification",
        "pred_lat",
        "pred_lon",
        "true_lat",
        "true_lon",
        "err_km",
        "radius_80",
        "radius_90",
        "inside_80",
        "inside_90",
        "inside_80_rate",
        "inside_90_rate",
        "confidence_level",
        "suspect",
        "suspect_z",
    ]
    return out[cols].sort_values("err_km", ascending=False).reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--cv-dir", default="outputs/cv")
    parser.add_argument("--reports", default="outputs/reports")
    parser.add_argument("--output-dir", default="outputs/reports/confidence")
    args = parser.parse_args(argv)
    params = load_params()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds = load_predictions(args.cv_dir)
    best_info = read_json(Path(args.reports) / "best.json")
    suspects = pd.read_csv(Path(args.reports) / "suspect_places.csv")
    split = params["figures"]["confidence_split"]
    best = select(preds, best_info["recommended"])

    city = city_table(best, suspects, split)
    city.to_csv(out / "city_confidence.csv", index=False)
    calibration_table(preds).to_csv(out / "calibration.csv", index=False)
    keys = {"baseline": best_info["baseline"], "recommended": best_info["recommended"]}
    reliability(preds, keys).to_csv(out / "reliability.csv", index=False)
    metrics: dict[str, Any] = {}
    for sp, g in best.groupby("split"):
        row = calibration_row(g)
        metrics[sp] = {
            k: round(v, 4)
            for k, v in row.items()
            if k.startswith(("coverage", "spearman", "radius", "mae_"))
        }
    write_json(metrics, out / "metrics.json")
    m = metrics[split]
    print(
        f"recommended method, {split} CV: coverage 80 % = {m['coverage_80']:.3f}, "
        f"90 % = {m['coverage_90']:.3f}, Spearman(radius, error) = {m['spearman_radius_error']:.3f}"
    )


if __name__ == "__main__":
    main()
