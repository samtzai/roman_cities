"""All figures render from a tiny synthetic pipeline run (no cache, no network)."""

import os

import matplotlib.pyplot as plt
import pytest

from src.aggregate import paired_tests, select_best, summary_table
from src.confidence import calibration_row, city_table, select
from src.figures.basemap import STYLE, Basemap, FiguresDataMissing
from src.figures.clear import fig_problem, methods
from src.figures.confidence import fig_confidence
from src.figures.correction import fig_correction, fig_grid
from src.figures.data import fig_data
from src.figures.results import fig_results
from src.suspects import find_suspects
from src.utils.io import write_json
from tests.helpers import run_all, synthetic_places
from tests.test_aggregate import PARAMS


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pipe")
    df = synthetic_places(90, noise_deg=0.2)
    df.loc[0, "City"] = "CORDUBA"
    preds, maps = run_all(df)
    for (split, data, model), m in maps.items():
        write_json(m, tmp / "cv" / split / data / model / "maps.json")
        sub = preds[(preds.split == split) & (preds.data == data) & (preds.model == model)]
        sub.to_csv(tmp / "cv" / split / data / model / "predictions.csv", index=False)
    summary = summary_table(preds)
    tests = paired_tests(preds, PARAMS)
    best = select_best(summary, PARAMS)
    sus = find_suspects(df, {"kind": "linear"}, 3.0, 5, 1, 0)
    rec = select(preds, best["best"])
    city = city_table(rec, sus, "loo")
    metrics = {sp: calibration_row(g) for sp, g in rec.groupby("split")}
    return tmp, df, summary, tests, best, city, metrics


def test_all_figures_render(run):
    tmp, df, summary, tests, best, city, metrics = run
    plt.rcParams.update(STYLE)
    meth = methods(best)
    bm = Basemap.synthetic()
    out = tmp / "fig"
    paths = [
        fig_problem(bm, df, out),
        fig_data(bm, df, None, out),
        fig_correction(bm, df, tmp / "cv", summary, meth, out),
        fig_grid(bm, df, tmp / "cv", summary, meth, out),
        fig_results(summary, tests, best, out),
        fig_confidence(bm, city, metrics, out),
    ]
    for p in paths:
        assert p and all(os.path.getsize(x) > 1000 for x in p)


def test_missing_cache_gives_clear_error(tmp_path):
    with pytest.raises(FiguresDataMissing, match="download_geodata"):
        Basemap.from_cache(str(tmp_path))
