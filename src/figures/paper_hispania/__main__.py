"""
Stage ``paper_figures``: the figures of the Hispania paper (98 cities), journal artwork.

Body: Figure_1 Ptolemy's frame and his graticule warped onto the modern map, Figure_2 the three
orders (maps and LOO / 10-fold / block errors), Figure_3 residual diagnostics, Figure_4 'what
Ptolemy knew' (zone 1σ ellipses and 90 % regions, residual vectors, coastal / inland /
north-western errors), Figure_5 semivariogram, kriging gain and calibration curve. (Figure_6, the
calculator screenshot, lives in the manuscript repository.) Supplementary: Figure_S1
influence/robust coefficients, Figure_S2 LISA, Figure_S3 tails of the kσ ellipse, Figure_S4 the
zones of orders 2 and 3, Figure_S5 the 98 towns by province. Each figure is a vector PDF plus
a ``figures.paper.dpi`` PNG.

    python3 -m src.figures.paper_hispania --paper-dir outputs/paper --geodata data/geodata \\
        --output-dir outputs/paper/figures
"""

from __future__ import annotations

import argparse
import os

from src.figures.basemap import Basemap
from src.figures.data import fig_data
from src.figures.paper_hispania import figs
from src.figures.style import make_style, use_style
from src.utils.params import load_params


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paper-dir", default="outputs/paper")
    ap.add_argument("--geodata", default="data/geodata")
    ap.add_argument("--output-dir", default="outputs/paper/figures")
    args = ap.parse_args(argv)
    p = load_params()
    d = figs.read_all(args.paper_dir)
    out = args.output_dir
    style = make_style("paper", p["figures"]["paper"])
    style.sizes.update(figs.SIZES)
    bm = Basemap.from_cache(args.geodata)
    pl = d["places"].assign(is_original98=True, place_type="city", confidence="curated")
    with use_style(style):
        made = []
        for q in fig_data(bm, pl, None, out):
            dst = os.path.join(out, "Figure_S5_data" + os.path.splitext(q)[1])
            os.replace(q, dst)
            made.append(dst)
        made += figs.fig_opening(bm, d["places"], out)
        made += figs.fig_orders(bm, d["places"], d["preds"], d["table"], out)
        made += figs.fig_diagnostics(d["diag"], d["infl"], out)
        made += figs.fig_knowledge(bm, d["places"], d["zones"], d["cities"], d["ktowns"], out)
        made += figs.fig_spatial(d["places"], d["vg"], d["sp_metrics"], d["lisa"], d["cov"], out)
        made += figs.fig_zones_orders(bm, d["places"], d["zones"], d["cities"], out)
        made += figs.fig_influence(d["coefs"], out)
        made += figs.fig_lisa(bm, d["places"], d["lisa"], out)
        made += figs.fig_tails(d["ell_city"], out)
    print("\n".join(made))


if __name__ == "__main__":
    main()
