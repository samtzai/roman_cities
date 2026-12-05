"""
Stage ``figures``: the figures of the project, in every style of ``figures.styles``.

0 the data (place types); 1 the problem; 2 the correction (leave-one-out predictions in the style
of 1b); 2b the warped grid with its jackknife stability;
3 how good (leave-one-out error per method); 4 per-city confidence (slides) and
4 calibration (reliability curve of circles and ellipses); 5 residuals (is the error
near the floor?).

Each style (``src/figures/style.py``) goes to ``<output-dir>/<style>/``: ``slides`` = the
informative look, ``paper`` = journal artwork at final size. ``figures.skip`` lists figures not
drawn in a style (the paper has no residuals figure).

    python3 -m src.figures --cv-dir outputs/cv --reports outputs/reports \\
        --output-dir outputs/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.figures.basemap import Basemap
from src.figures.calibration import fig_calibration
from src.figures.clear import cell_predictions, fig_problem, methods
from src.figures.confidence import fig_confidence
from src.figures.correction import fig_correction, fig_grid
from src.figures.data import fig_data
from src.figures.residuals import fig_residuals
from src.figures.results import fig_results
from src.figures.style import make_style, use_style
from src.utils.io import read_json
from src.utils.params import load_params


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--cv-dir", default="outputs/cv")
    parser.add_argument("--reports", default="outputs/reports")
    parser.add_argument("--output-dir", default="outputs/figures")
    args = parser.parse_args(argv)
    params = load_params()
    fp = params["figures"]
    rep = Path(args.reports)
    places = pd.read_csv(args.data)
    summary = pd.read_csv(rep / "summary.csv")
    tests = pd.read_csv(rep / "paired_tests.csv")
    best = read_json(rep / "best.json")
    meth = methods(best)
    bm = Basemap.from_cache(params["geodata"]["cache_dir"])
    city = pd.read_csv(rep / "confidence" / "city_confidence.csv")
    conf = read_json(rep / "confidence" / "metrics.json")
    raw = pd.read_excel(params["dataset"]["path"])
    excluded = raw[raw.is_island.astype(bool) | raw.duplicate_of.notna()]
    figures = {
        "data": lambda out: fig_data(bm, places, excluded, out),
        "problem": lambda out: fig_problem(bm, places, out),
        "correction": lambda out: fig_correction(bm, places, args.cv_dir, summary, meth, out),
        "grid": lambda out: fig_grid(bm, places, args.cv_dir, summary, meth, out),
        "how_good": lambda out: fig_results(summary, tests, best, out),
        "confidence": lambda out: fig_confidence(bm, city, conf, out),
        "calibration": lambda out: fig_calibration(
            pd.read_csv(rep / "ellipses" / "calibration_curve.csv"), out
        ),
        "residuals": lambda out: fig_residuals(
            bm,
            pd.read_csv(rep / "residuals" / "variogram.csv"),
            read_json(rep / "residuals" / "metrics.json"),
            cell_predictions(args.cv_dir, "loo", meth["best"][0]),
            fp["residuals_radius_km"],
            out,
        ),
    }
    for name in fp["styles"]:
        out = Path(args.output_dir) / name
        skip = set(fp.get("skip", {}).get(name, []))
        with use_style(make_style(name, fp.get("paper"))):
            for fig_name, draw in figures.items():
                if fig_name in skip:
                    continue
                paths = draw(out)
                print(f"{name:<7} {fig_name:<11} " + "  ".join(str(x) for x in paths))


if __name__ == "__main__":
    main()
