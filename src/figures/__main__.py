"""
Stage ``figures``: the plain-language figures of the project.

1-4 the problem, the correction, Ptolemy's grid, how good (``src/figures/clear.py``);
5   the experiment matrix (``src/figures/matrix.py``);
6-7 calibration of the per-city confidence and the confidence map
    (``src/figures/confidence.py``).

    python3 -m src.figures --cv-dir outputs/cv --reports outputs/reports \\
        --output-dir outputs/figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.figures.basemap import STYLE, Basemap
from src.figures.clear import fig_correction, fig_grid, fig_how_good, fig_problem, methods
from src.figures.confidence import fig_calibration, fig_confidence_map
from src.figures.matrix import fig_matrix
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
    meth = methods(best, params)
    split = params["figures"]["confidence_split"]
    bm = Basemap.from_cache(params["geodata"]["cache_dir"])
    conf = rep / "confidence"
    city = pd.read_csv(conf / "city_confidence.csv")
    paths = {
        "problem": fig_problem(bm, places, out),
        "correction": fig_correction(bm, args.cv_dir, summary, meth, out, split=split),
        "grid": fig_grid(bm, places, out),
        "how_good": fig_how_good(summary, meth, out),
        "matrix": fig_matrix(summary, tests, best, out),
        "calibration": fig_calibration(
            pd.read_csv(conf / "reliability.csv"),
            city,
            read_json(conf / "metrics.json"),
            split,
            out,
        ),
        "confidence_map": fig_confidence_map(bm, city, split, out),
    }
    for name, p in paths.items():
        print(f"{name:<15} " + "  ".join(str(x) for x in p))


if __name__ == "__main__":
    main()
