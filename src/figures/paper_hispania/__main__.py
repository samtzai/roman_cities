"""
Stage ``paper_figures``: the figures of the Hispania paper (98 cities), journal artwork.

Body: Figure_1 the data (the 98), Figure_2 the problem, Figure_3 the three orders, Figure_4
residual diagnostics, Figure_5 residual vectors and semivariogram, Figure_6 the 1σ ellipse and 95 %
conformal region by zones (order 1), Figure_7 the zones of orders 2 and 3. Supplementary:
Figure_S1 influence/robust coefficients, Figure_S2 LISA, Figure_S3 calibration curve, Figure_S4
tails of the kσ ellipse. Each figure is a vector PDF plus a ``figures.paper.dpi`` PNG.

    python3 -m src.figures.paper_hispania --paper-dir outputs/paper --geodata data/geodata \\
        --output-dir outputs/paper/figures
"""

from __future__ import annotations

import argparse
import os

from src.figures.basemap import Basemap
from src.figures.clear import fig_problem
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
        for fn, name in ((fig_data, "Figure_1_data"), (fig_problem, "Figure_2_problem")):
            paths = fn(bm, pl, None, out) if fn is fig_data else fn(bm, pl, out)
            for q in paths:
                dst = os.path.join(out, name + os.path.splitext(q)[1])
                os.replace(q, dst)
                made.append(dst)
        made += figs.fig_orders(bm, d["places"], d["preds"], d["table"], out)
        made += figs.fig_diagnostics(d["diag"], d["infl"], out)
        c1 = d["cities"][d["cities"].degree == 1]
        made += figs.fig_spatial(bm, d["places"], c1, d["vg"], d["sp_metrics"], out)
        made += figs.fig_zones(bm, d["places"], d["zones"], d["cities"], out)
        made += figs.fig_zones_orders(bm, d["places"], d["zones"], d["cities"], out)
        made += figs.fig_influence(d["coefs"], out)
        made += figs.fig_lisa(bm, d["places"], d["lisa"], out)
        made += figs.fig_calibration(d["cov"], d["ell_city"], out)
        made += figs.fig_tails(d["ell_city"], out)
    print("\n".join(made))


if __name__ == "__main__":
    main()
