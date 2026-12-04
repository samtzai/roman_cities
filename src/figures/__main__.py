"""
Stage ``figures``: the seven plain-language figures of the project.

0 the data (place types); 1 the problem; 2 the correction (leave-one-out predictions in the style
of 1b); 2b the warped grid with its jackknife stability;
3 how good (leave-one-out error per method); 4 per-city confidence; 5 residuals (is the error
near the floor?).

    python3 -m src.figures --cv-dir outputs/cv --reports outputs/reports \\
        --output-dir outputs/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.figures.basemap import STYLE, Basemap
from src.figures.clear import cell_predictions, fig_problem, methods
from src.figures.confidence import fig_confidence
from src.figures.correction import fig_correction, fig_grid
from src.figures.data import fig_data
from src.figures.residuals import fig_residuals
from src.figures.results import fig_results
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
    plt.rcParams.update(STYLE)
    rep = Path(args.reports)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    places = pd.read_csv(args.data)
    summary = pd.read_csv(rep / "summary.csv")
    tests = pd.read_csv(rep / "paired_tests.csv")
    best = read_json(rep / "best.json")
    meth = methods(best)
    bm = Basemap.from_cache(params["geodata"]["cache_dir"])
    city = pd.read_csv(rep / "confidence" / "city_confidence.csv")
    raw = pd.read_excel(params["dataset"]["path"])
    excluded = raw[raw.is_island.astype(bool) | raw.duplicate_of.notna()]
    paths = {
        "data": fig_data(bm, places, excluded, out),
        "problem": fig_problem(bm, places, out),
        "correction": fig_correction(bm, places, args.cv_dir, summary, meth, out),
        "grid": fig_grid(bm, places, args.cv_dir, summary, meth, out),
        "how_good": fig_results(summary, tests, best, out),
        "confidence": fig_confidence(bm, city, read_json(rep / "confidence" / "metrics.json"), out),
        "residuals": fig_residuals(
            bm,
            pd.read_csv(rep / "residuals" / "variogram.csv"),
            read_json(rep / "residuals" / "metrics.json"),
            cell_predictions(args.cv_dir, "loo", meth["best"][0]),
            params["figures"]["residuals_radius_km"],
            out,
        ),
    }
    for name, p in paths.items():
        print(f"{name:<12} " + "  ".join(str(x) for x in p))


if __name__ == "__main__":
    main()
