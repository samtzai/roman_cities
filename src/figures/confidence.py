"""
Figures 6-7: does the per-city confidence match the real site?

6. ``6_calibration``    reliability curve (nominal vs observed coverage), predicted 90 % radius
   vs actual error, and the error of the cities in each confidence level;
7. ``7_confidence_map`` 90 % circles around the predictions and whether the real site is
   inside.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from src.figures.basemap import INK, OI, _save, draw_basemap, project
from src.figures.clear import FAMOUS, HALO, _frame

INSIDE, OUTSIDE = OI["green"], OI["vermillion"]
LEVEL_COLORS = {"alta": OI["blue"], "media": OI["orange"], "baja": OI["purple"]}


def fig_calibration(reliability: pd.DataFrame, city: pd.DataFrame, metrics: dict, split, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0), gridspec_kw={"wspace": 0.3})
    a1, a2, a3 = axes
    # (a) reliability
    a1.plot([0, 1], [0, 1], color="#999999", lw=0.8, ls="--", label="perfect calibration")
    styles = {("best", "spatial"): ("-", OI["blue"]), ("best", "random"): (":", OI["blue"])}
    styles |= {("baseline", "spatial"): ("-", "#8c8c8c"), ("baseline", "random"): (":", "#8c8c8c")}
    for (name, sp), g in reliability.groupby(["method", "split"]):
        ls, col = styles.get((name, sp), ("-", INK))
        a1.plot(g.nominal, g.empirical, ls=ls, color=col, lw=1.4, label=f"{name}, {sp} CV")
    for lv in (0.8, 0.9):
        a1.axvline(lv, color="#dddddd", lw=0.6, zorder=0)
    a1.set_xlim(0, 1)
    a1.set_ylim(0, 1)
    a1.set_aspect("equal")
    a1.set_xlabel("promised coverage (radius level)")
    a1.set_ylabel("observed share of real sites inside")
    a1.legend(fontsize=6.5, loc="upper left")
    a1.set_title("(a) Are the radii honest?", loc="left")
    # (b) radius vs error
    ins = city.inside_90.astype(bool)
    a2.scatter(
        city.radius_90[ins], city.err_km[ins], s=10, c=INSIDE, lw=0, alpha=0.8, label="inside"
    )
    a2.scatter(city.radius_90[~ins], city.err_km[~ins], s=14, c=OUTSIDE, lw=0, label="outside")
    lim = max(city.radius_90.max(), city.err_km.max()) * 1.05
    a2.plot([0, lim], [0, lim], color="#999999", lw=0.8, ls="--")
    a2.set_xlim(0, lim)
    a2.set_ylim(0, lim)
    a2.set_xlabel("predicted 90 % radius (km)")
    a2.set_ylabel("actual error (km)")
    m = metrics[split]
    a2.text(
        0.03,
        0.97,
        f"inside 80 %: {100 * m['coverage_80']:.0f} %\n"
        f"inside 90 %: {100 * m['coverage_90']:.0f} %\n"
        f"Spearman(radius, error) = {m['spearman_radius_error']:.2f}",
        transform=a2.transAxes,
        va="top",
        fontsize=7,
    )
    a2.legend(fontsize=6.5, loc="lower right", title="real site vs 90 % circle", title_fontsize=6.5)
    a2.set_title("(b) Predicted radius vs actual error", loc="left")
    # (c) error per level
    levels = ["alta", "media", "baja"]
    errs = [city.err_km[city.confidence_level == lv] for lv in levels]
    bp = a3.boxplot(errs, tick_labels=levels, patch_artist=True, widths=0.55, showfliers=True)
    for patch, lv in zip(bp["boxes"], levels, strict=True):
        patch.set_facecolor(LEVEL_COLORS[lv])
        patch.set_alpha(0.55)
    for i, (lv, e) in enumerate(zip(levels, errs, strict=True), start=1):
        cov = city.inside_90[city.confidence_level == lv].mean() if len(e) else np.nan
        a3.text(
            i,
            a3.get_ylim()[1] * 0.98,
            f"n={len(e)}\n{100 * cov:.0f} % in",
            ha="center",
            va="top",
            fontsize=6.5,
        )
    a3.set_ylabel("actual error (km)")
    a3.set_xlabel("confidence level")
    a3.set_title("(c) Error by confidence level", loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    _frame(
        fig,
        "Can we trust the confidence given to each city?",
        "Each held-out place gets a circle that should contain the real site 80 % or 90 % of the "
        "time, and a level alta / media / baja.",
        f"Best method, {split} cross-validation (first repeat in b-c, all 5 in a). Radii are "
        "calibrated only on the training places (normalised split-conformal on inner out-of-fold "
        "errors; difficulty from manuscript disagreement, errors of the nearest training places, "
        "new place, identification confidence). Levels = tertiles of the training radii.",
    )
    return _save(fig, out_dir, "6_calibration")


def fig_confidence_map(bm, city: pd.DataFrame, split, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0), gridspec_kw={"wspace": 0.04})
    a1, a2 = axes
    draw_basemap(a1, bm, rivers=False, labels=True)
    draw_basemap(a2, bm, rivers=False, labels=False, scalebar=False)
    px, py = project(city.pred_lon.to_numpy(), city.pred_lat.to_numpy())
    tx, ty = project(city.true_lon.to_numpy(), city.true_lat.to_numpy())
    ins = city.inside_90.astype(bool).to_numpy()
    show = city.City.isin(FAMOUS).to_numpy() | ~ins
    for i in np.flatnonzero(show):
        col = INSIDE if ins[i] else OUTSIDE
        a1.add_patch(
            Circle((px[i], py[i]), city.radius_90.iloc[i], fc=col, ec=col, alpha=0.08, lw=0)
        )
        a1.add_patch(
            Circle((px[i], py[i]), city.radius_90.iloc[i], fc="none", ec=col, lw=0.9, alpha=0.9)
        )
        a1.plot([px[i], tx[i]], [py[i], ty[i]], color=col, lw=0.7, zorder=4)
        a1.scatter(px[i], py[i], s=8, marker="+", c=col, lw=0.8, zorder=5)
        a1.scatter(tx[i], ty[i], s=14, c=INK, ec="white", lw=0.4, zorder=6)
        name = city.City.iloc[i]
        if name in FAMOUS:
            a1.annotate(
                FAMOUS[name][0].split("\n")[0],
                (tx[i], ty[i]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=5.8,
                path_effects=HALO,
                zorder=7,
            )
    a1.legend(
        handles=[
            Line2D([], [], color=INSIDE, lw=1, label="90 % circle, real site inside"),
            Line2D([], [], color=OUTSIDE, lw=1, label="90 % circle, real site outside"),
            Line2D([], [], ls="", marker="+", color=INK, label="prediction"),
            Line2D([], [], ls="", marker="o", ms=4, mfc=INK, mec="white", label="real site"),
        ],
        loc="lower right",
        fontsize=6.5,
    )
    a1.set_title(
        f"(a) Ten well-known cities and every miss ({(~ins).sum()} of {len(city)} places)",
        loc="left",
    )
    for lv, col in LEVEL_COLORS.items():
        s = (city.confidence_level == lv).to_numpy()
        a2.scatter(
            tx[s & ins], ty[s & ins], s=16, c=col, ec="white", lw=0.4, zorder=5, label=f"{lv}"
        )
        a2.scatter(tx[s & ~ins], ty[s & ~ins], s=26, c=col, marker="X", ec=INK, lw=0.4, zorder=6)
    a2.legend(
        handles=[
            *[
                Line2D(
                    [], [], ls="", marker="o", ms=5, mfc=c, mec="white", label=f"confidence {lv}"
                )
                for lv, c in LEVEL_COLORS.items()
            ],
            Line2D(
                [],
                [],
                ls="",
                marker="X",
                ms=5,
                mfc="#bbbbbb",
                mec=INK,
                label="outside its 90 % circle",
            ),
        ],
        loc="lower right",
        fontsize=6.5,
    )
    a2.set_title("(b) Confidence level of every place (at its real site)", loc="left")
    cov = 100 * ins.mean()
    _frame(
        fig,
        "Confidence circles: where is the real site?",
        f"The real site falls inside the predicted 90 % circle for {cov:.0f} % of the places.",
        f"Best method, {split} cross-validation, first repeat; all {len(city)} places (98 curated "
        "cities and the new places). Circle radius = predicted 90 % radius of that place. Misses "
        "are often places flagged as suspect (possible copying errors or wrong identifications), "
        "see city_confidence.csv.",
    )
    return _save(fig, out_dir, "7_confidence_map")
