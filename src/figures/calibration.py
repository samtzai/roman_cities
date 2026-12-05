"""
Figure 4 (paper): calibration of the confidence regions of the best method.

Observed coverage under leave-one-out against the nominal level (50-99 %, every 1 %), for the
conformal circles and the global-Sigma ellipses (``calibration_curve`` stage: the conformal
quantile recomputed at every level, never interpolated). The diagonal is perfect calibration;
the grey band is the central 95 % range of the observed coverage of a perfectly calibrated
method with the same number of places (binomial), so a curve inside it deviates only by noise.
The 80 % and 90 % levels used by the calculator are marked.
"""

from __future__ import annotations

import pandas as pd

from src.figures.basemap import INK, OI, _save, new_figure
from src.figures.style import current

CURVES = {  # region -> (label, colour, linestyle, marker, filled, marker scale)
    "ellipse_global": ("Ellipses (global $\\Sigma$)", OI["vermillion"], "--", "s", False, 1.5),
    "circle": ("Circles", OI["blue"], "-", "o", True, 1.0),
}
MARKED = (0.8, 0.9)


def fig_calibration(curve: pd.DataFrame, out_dir):
    st = current()
    fig = new_figure("4_calibration")
    ax = fig.add_subplot()
    ref = curve[curve.region == "circle"].sort_values("level")
    x = 100 * ref.level.to_numpy()
    ax.fill_between(x, 100 * ref.band_lo, 100 * ref.band_hi, color="#e6e6e6", lw=0, zorder=1,
                    label=f"95 % binomial range (n = {int(ref.n.iloc[0])})")  # fmt: skip
    ax.plot([50, 100], [50, 100], color=INK, lw=0.5, zorder=2, label="nominal")
    for z, (region, (label, color, ls, marker, filled, k)) in enumerate(CURVES.items()):
        g = curve[curve.region == region].sort_values("level")
        ax.plot(100 * g.level, 100 * g.coverage, color=color, ls=ls, zorder=3 + z, label=label,
                lw=0.9 if st.paper else 1.6)  # fmt: skip
        m = g[g.level.round(2).isin(MARKED)]
        ax.plot(100 * m.level, 100 * m.coverage, ls="", marker=marker, color=color, zorder=5 + z,
                ms=k * (2.6 if st.paper else 5), mfc=color if filled else "white",
                mew=0.7 if st.paper else 1.0)  # fmt: skip
    ax.set_xlim(50, 100)
    ax.set_ylim(40, 100)
    ax.set_xticks(range(50, 101, 10))
    ax.set_yticks(range(40, 101, 10))
    ax.set_xlabel("Nominal level (%)")
    ax.set_ylabel("Observed coverage (%)")
    h, lab = ax.get_legend_handles_labels()
    order = [0, 1, 3, 2]  # band, nominal, circles, ellipses
    ax.legend([h[i] for i in order], [lab[i] for i in order], loc="lower right")
    if not st.paper:
        ax.grid(color="#eeeeee", lw=0.5, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    st.frame(
        fig,
        "Do the confidence regions keep their promise?",
        "Observed share of real sites inside the region against the promised level, "
        "leave-one-out, best method.",
        "Conformal quantile recomputed at every level (50-99 %). Grey: what a perfectly "
        "calibrated method shows by chance with this many places. Markers: 80 % and 90 %.",
    )
    return _save(fig, out_dir, "4_calibration")
