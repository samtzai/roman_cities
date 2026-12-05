"""Spatial-block robustness report."""

import numpy as np
import pandas as pd

from src.aggregate import paired_tests, select_best, summary_table
from src.robustness import block_stats, cell_metrics, nearest_known_km, results_markdown
from src.run_cv import run_cell
from src.splits import build_spatial_splits
from tests.helpers import cell, run_all, synthetic_places
from tests.test_aggregate import PARAMS


def _spatial_preds(df, splits):
    import tempfile
    from pathlib import Path

    from src.splits import load_folds
    from src.utils.io import write_json

    with tempfile.TemporaryDirectory() as d:
        write_json(splits, Path(d) / "s.json")
        folds = load_folds(Path(d) / "s.json", "spatial")
    preds = []
    for data, subset in (("d0_98", "original"), ("d1_241", "all")):
        for model in ("linear", "province_pooled"):
            p, _ = run_cell(cell(df, subset, model), folds)
            for k, v in reversed({"split": "spatial", "data": data, "model": model}.items()):
                p.insert(0, k, v)
            preds.append(p)
    return pd.concat(preds, ignore_index=True)


def test_nearest_known_is_farther_without_the_block():
    df = synthetic_places(60)
    block = np.asarray(build_spatial_splits(df, 6, seed=0)["block"])
    assert np.all(nearest_known_km(df, block) >= nearest_known_km(df, None) - 1e-9)


def test_robustness_report():
    df = synthetic_places(90, noise_deg=0.15)
    splits = build_spatial_splits(df, 6, seed=0)
    preds = _spatial_preds(df, splits)
    summary = summary_table(preds)
    tests = paired_tests(preds, PARAMS)
    assert len(tests) == 3 and set(tests.split) == {"spatial"}
    loo = summary_table(run_all(df)[0])
    best = select_best(loo, PARAMS)
    cells = cell_metrics(summary, loo, tests)
    assert len(cells) == 4 and all(c["loo_mae_km"] is not None for c in cells.values())
    assert "holm_p" not in cells["d0_98/linear/none"] and "holm_p" in cells["d1_241/linear/none"]
    blocks = block_stats(splits, df)
    assert blocks["n_blocks"] == 6
    md = results_markdown(cells, best, blocks)
    assert "spatial MAE" in md and "baseline" in md
    assert md.count("\n| d0_98 |") + md.count("\n| d1_241 |") == 4
