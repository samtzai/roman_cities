"""All figures render from a tiny synthetic pipeline run (no cache, no network)."""

import os

import matplotlib.pyplot as plt
import pytest

from src.aggregate import cell_groups, load_predictions, paired_tests, select_best, summary_table
from src.confidence import calibration_row, city_table, reliability, select
from src.figures.basemap import STYLE, Basemap, FiguresDataMissing
from src.figures.clear import fig_correction, fig_grid, fig_how_good, fig_problem, methods
from src.figures.confidence import fig_calibration, fig_confidence_map
from src.figures.matrix import fig_matrix
from src.run_cv import Cell, run_cell
from src.splits import make_splits
from src.suspects import find_suspects
from tests.helpers import synthetic_places
from tests.test_aggregate import PARAMS

CELLS = [
    ("d0_98", "original", "linear", {"kind": "linear"}),
    ("d1_241", "all", "linear", {"kind": "linear"}),
    ("d1_241", "all", "province_pooled", {"kind": "province_linear", "alpha": 20.0}),
]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipe")
    df = synthetic_places(90, noise_deg=0.2)
    df.loc[0, "City"] = "CORDUBA"
    for split in ("random", "spatial"):
        folds = list(make_splits(df, 5, 2, split, 42, 10))
        todo = [(c, Cell(df, c[1], c[3], {"method": "none"}, {}, 5, 0, ("none",))) for c in CELLS]
        todo.append((("raw", "all", "raw", None), Cell(df, "all", None, {}, {}, 0, 0, ("none",))))
        for (data, _, model, _), cell in todo:
            p, _ = run_cell(cell, folds)
            for k, v in reversed(
                {"split": split, "data": data, "model": model, "cleaning": "none"}.items()
            ):
                p.insert(0, k, v)
            d = tmp / "cv" / split / ("raw" if data == "raw" else f"{data}/{model}/none")
            d.mkdir(parents=True)
            p.to_csv(d / "predictions.csv", index=False)
    preds = load_predictions(tmp / "cv")
    groups = cell_groups(PARAMS)
    summary = summary_table(preds, groups)
    tests, _ = paired_tests(preds, PARAMS, groups)
    best = select_best(summary, PARAMS)
    sus = find_suspects(df, {"kind": "linear"}, 3.0, 5, 1, 0)
    bp = select(preds, best["best"])
    city = city_table(bp, sus, "spatial")
    rel = reliability(preds, {"baseline": best["baseline"], "best": best["best"]})
    metrics = {sp: calibration_row(g) for sp, g in bp.groupby("split")}
    return tmp, df, summary, tests, best, city, rel, metrics


def test_all_figures_render(run):
    tmp, df, summary, tests, best, city, rel, metrics = run
    plt.rcParams.update(STYLE)
    params = {
        "figures": {
            "per_province": {"data": "d1_241", "model": "province_pooled", "cleaning": "none"}
        }
    }
    meth = methods(best, params)
    bm = Basemap.synthetic()
    out = tmp / "fig"
    paths = [
        fig_problem(bm, df, out),
        fig_correction(bm, tmp / "cv", summary, meth, out),
        fig_grid(bm, df, out),
        fig_how_good(summary, meth, out),
        fig_matrix(summary, tests, best, out),
        fig_calibration(rel, city, metrics, "spatial", out),
        fig_confidence_map(bm, city, "spatial", out),
    ]
    for p in paths:
        assert p and all(os.path.getsize(x) > 1000 for x in p)
    assert (out / "method_scores.csv").exists()


def test_missing_cache_gives_clear_error(tmp_path):
    with pytest.raises(FiguresDataMissing, match="download_geodata"):
        Basemap.from_cache(str(tmp_path))
