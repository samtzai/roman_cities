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
from src.figures.style import MM, current, make_style, use_style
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


@pytest.mark.parametrize("style", ["slides", "paper"])
def test_all_figures_render(run, style):
    tmp, df, summary, tests, best, city, metrics = run
    plt.rcParams.update(STYLE)
    meth = methods(best)
    bm = Basemap.synthetic()
    out = tmp / "fig" / style
    with use_style(make_style(style)):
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


def test_paper_style_is_journal_artwork(run, tmp_path):
    from PIL import Image

    tmp, df, summary, tests, best, city, metrics = run
    st = make_style("paper", {"single_mm": 88, "double_mm": 183, "dpi": 300, "font_pt": 7})
    assert st.paper and st.rc["pdf.fonttype"] == 42 and st.rc["font.size"] == 7
    assert current().name == "slides"
    with use_style(st):
        assert current() is st and plt.rcParams["pdf.fonttype"] == 42
        png, pdf = fig_results(summary, tests, best, tmp_path)
        png2, _ = fig_problem(Basemap.synthetic(), df, tmp_path)
    assert current().name == "slides"
    for path, width_mm in ((png, 88), (png2, 183)):
        w_px = Image.open(path).size[0]
        assert 0.85 * width_mm <= w_px / 300 / MM <= width_mm + 0.5  # final size, not scaled
    assert b"FontFile2" in open(pdf, "rb").read()  # TrueType fonts embedded


def test_unknown_style():
    with pytest.raises(ValueError, match="unknown figure style"):
        make_style("poster")


def test_missing_cache_gives_clear_error(tmp_path):
    with pytest.raises(FiguresDataMissing, match="download_geodata"):
        Basemap.from_cache(str(tmp_path))
