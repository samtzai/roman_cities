"""
Figure 5: is the remaining error near the floor? (stage ``residuals``, ``src/residuals.py``)

(a) vector Moran's I of the leave-one-out residuals per distance bin, with the 95 % band of the
permutation null: only places closer than ~50 km share part of their error.
(b) the best method's residual vectors (prediction -> real site) at true scale.
(c) average error: shift only, the map, the map + a local (IDW) correction of its residuals with
neighbours found around the predicted position (usable) and around the real site (oracle).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from src.figures.basemap import INK, OI, _save, draw_basemap
from src.figures.clear import _frame
from src.figures.correction import _arrows

LABEL = {
    "baseline": "baseline (linear, 98 cities)",
    "best": "best (lowest leave-one-out error)",
}
COLOR = {"baseline": INK, "best": OI["blue"]}


def _moran(ax, vario: pd.DataFrame):
    for k, (name, v) in enumerate(vario.groupby("method", sort=False)):
        x = v.h_km.to_numpy() + (k - 0.5) * 6
        ax.fill_between(
            v.h_km, v.moran_null_lo, v.moran_null_hi, color=COLOR[name], alpha=0.08, lw=0
        )
        ax.plot(x, v.moran_i, "o-", color=COLOR[name], ms=4, lw=1.2, label=LABEL[name])
        for xi, yi, p in zip(x, v.moran_i, v.p_value, strict=True):
            if p < 0.05:
                ax.annotate(f"p={p:.3f}", (xi, yi), xytext=(4, 4), textcoords="offset points",
                            fontsize=6.5, color=COLOR[name])  # fmt: skip
    ax.axhline(0, color="#999999", lw=0.6)
    ax.set_xlabel("distance between the real sites (km)")
    ax.set_ylabel("Moran's I of the residual vectors")
    ax.set_title("(a) do nearby places share their error?", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)


def _bars(ax, metrics: dict, radius: int):
    rows = []
    for name, m in metrics.items():
        rows += [
            (name, "shift only", m["shift_only_mae_km"]),
            (name, "map (no prior)", m["idw_map_mae_km"]),
            (name, f"+ local IDW, {radius} km", m["idw_predicted"][f"r{radius}"]["mae_km"]),
            (name, "+ local IDW, oracle", m["idw_true_site"][f"r{radius}"]["mae_km"]),
        ]
    labels = list(dict.fromkeys(r[1] for r in rows))
    y = np.arange(len(labels))
    for k, name in enumerate(metrics):
        vals = [r[2] for r in rows if r[0] == name]
        yy = y + (0.2 if k == 0 else -0.2)
        ax.barh(yy, vals, height=0.38, color=COLOR[name], alpha=0.85, label=LABEL[name])
        for yi, v in zip(yy, vals, strict=True):
            ax.text(v + 1.5, yi, f"{v:.1f}", va="center", fontsize=7)
    for yi, lab in zip(y, labels, strict=True):
        ax.text(0, yi - 0.45, lab, ha="left", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_yticks([])
    ax.set_ylim(len(labels) - 0.5, -0.8)
    ax.set_xlabel("average leave-one-out error on the 98 cities (km)")
    ax.set_title("(c) could a local correction gain? (colours as in a)", loc="left", fontsize=9)
    ax.set_xlim(0, 185)
    ax.spines[["top", "right", "left"]].set_visible(False)


def fig_residuals(bm, vario, residuals_metrics, pred_best, radius, out_dir):
    fig = plt.figure(figsize=(13.5, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.9, 1.5, 0.9], wspace=0.12)
    a, b, c = (fig.add_subplot(gs[0, i]) for i in range(3))
    _moran(a, vario)
    draw_basemap(b, bm, rivers=False, graticule=False, labels=False)
    g = pred_best[pred_best.is_original98.astype(bool)]
    norm = Normalize(0, 150)
    _arrows(b, g, norm)
    b.set_title("(b) best method: leave-one-out residuals (true scale)", loc="left", fontsize=9)
    _bars(c, residuals_metrics, radius)
    m = residuals_metrics["best"]
    _frame(
        fig,
        f"Is the remaining ~{m['map_mae_km']:.0f} km error near the floor?",
        "Neighbouring places share part of their error only below ~50 km; a local correction "
        "cannot use it, because a new site's predicted position is itself "
        f"~{m['map_mae_km']:.0f} km off.",
        f"(a) vector Moran's I of the leave-one-out residuals (real - predicted, km) per 50 km "
        f"bin; band = 95 % of 999 permutations; p = one-sided permutation p-value. "
        f"(b) arrows from the leave-one-out prediction to the real site, drawn at true scale. "
        f"(c) a local correction adds to the map the inverse-distance-weighted residuals of the "
        f"8 nearest training places within {radius} km of the predicted position; the oracle "
        f"searches them around the real site (not possible for an unknown site, an upper bound). "
        f"Shift only: {m['shift_only_mae_km']:.0f} km; map: {m['map_mae_km']:.1f} km.",
    )
    return _save(fig, out_dir, "5_residuals")
