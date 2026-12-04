"""
Figure 4: where can we trust a prediction? Per-city confidence against the real sites.

Left: the 90 % circle around the prediction of every miss and of ten well-known cities, green if
the real site is inside and orange if it is not; places on the suspect review list are ringed.
Right: the coverage check (observed share of real sites inside the 80 % / 90 % circles against the
promise) and the error of the places of each confidence level.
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
SPLIT_NAME = {"loo": "leave-one-out", "spatial": "spatial blocks"}


def _map(ax, bm, city, split):
    draw_basemap(ax, bm, rivers=False, labels=True)
    px, py = project(city.pred_lon.to_numpy(), city.pred_lat.to_numpy())
    tx, ty = project(city.true_lon.to_numpy(), city.true_lat.to_numpy())
    ins = city.inside_90.astype(bool).to_numpy()
    sus = city.suspect.astype(bool).to_numpy()
    show = city.City.isin(FAMOUS).to_numpy() | ~ins
    for i in np.flatnonzero(show):
        col = INSIDE if ins[i] else OUTSIDE
        r = city.radius_90.iloc[i]
        ax.add_patch(Circle((px[i], py[i]), r, fc=col, ec=col, alpha=0.08, lw=0))
        ax.add_patch(Circle((px[i], py[i]), r, fc="none", ec=col, lw=0.9, alpha=0.9))
        ax.plot([px[i], tx[i]], [py[i], ty[i]], color=col, lw=0.7, zorder=4)
        ax.scatter(px[i], py[i], s=8, marker="+", c=col, lw=0.8, zorder=5)
        ax.scatter(tx[i], ty[i], s=14, c=INK, ec="white", lw=0.4, zorder=6)
        name = city.City.iloc[i]
        if name in FAMOUS:
            ax.annotate(
                FAMOUS[name][0].split("\n")[0].split(" (")[0],
                (tx[i], ty[i]),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=5.8,
                path_effects=HALO,
                zorder=7,
            )
    ax.scatter(tx[sus], ty[sus], s=80, facecolors="none", edgecolors=INK, lw=1.0, zorder=7)
    for i in np.flatnonzero(sus):
        ax.annotate(
            city.City.iloc[i].split(" (")[0],
            (tx[i], ty[i]),
            xytext=(6, -8),
            textcoords="offset points",
            fontsize=5.5,
            style="italic",
            path_effects=HALO,
            zorder=8,
        )
    ax.legend(
        handles=[
            Line2D([], [], color=INSIDE, lw=1, label="90 % circle, real site inside"),
            Line2D([], [], color=OUTSIDE, lw=1, label="90 % circle, real site outside"),
            Line2D([], [], ls="", marker="+", color=INK, label="prediction"),
            Line2D([], [], ls="", marker="o", ms=4, mfc=INK, mec="white", label="real site"),
            Line2D([], [], ls="", marker="o", ms=8, mfc="none", mec=INK, label="suspect place"),
        ],
        loc="lower right",
        fontsize=6.5,
    )
    ax.set_title(
        f"Ten well-known cities and every miss ({(~ins).sum()} of {len(city)} places), "
        f"{SPLIT_NAME[split]}",
        loc="left",
    )


def _coverage(ax, metrics):
    levels = (80, 90)
    width = 0.25
    cols = {"loo": OI["blue"], "spatial": OI["orange"]}
    for j, lv in enumerate(levels):
        ax.bar(
            j - width, lv, width, color="#d9d9d9", zorder=2, label="promised" if j == 0 else None
        )
        for k, split in enumerate(("loo", "spatial")):
            v = 100 * metrics[split][f"coverage_{lv}"]
            ax.bar(
                j + k * width,
                v,
                width,
                color=cols[split],
                zorder=3,
                label=SPLIT_NAME[split] if j == 0 else None,
            )
            ax.text(j + k * width, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
        ax.text(j - width, lv + 1, f"{lv}", ha="center", va="bottom", fontsize=7, color="#666666")
    ax.set_xticks(range(len(levels)))
    ax.set_xticklabels([f"{lv} % circle" for lv in levels])
    ax.set_ylim(0, 160)
    ax.set_ylabel("real sites inside the circle (%)")
    ax.legend(fontsize=6.5, loc="upper right", ncol=1)
    rho = metrics["loo"]["spearman_radius_error"]
    ax.set_title("Is the promise kept?", loc="left")
    ax.text(
        0.02,
        0.97,
        f"circle size vs actual error:\nSpearman rho = {rho:.2f}",
        transform=ax.transAxes,
        va="top",
        fontsize=6.5,
        color="#444444",
    )


def _levels(ax, city):
    levels = ["alta", "media", "baja"]
    errs = [city.err_km[city.confidence_level == lv] for lv in levels]
    bp = ax.boxplot(errs, tick_labels=levels, patch_artist=True, widths=0.55, showfliers=True)
    for patch, lv in zip(bp["boxes"], levels, strict=True):
        patch.set_facecolor(LEVEL_COLORS[lv])
        patch.set_alpha(0.55)
    top = ax.get_ylim()[1]
    for i, (lv, e) in enumerate(zip(levels, errs, strict=True), start=1):
        cov = city.inside_90[city.confidence_level == lv].mean() if len(e) else np.nan
        ax.text(
            i,
            top * 1.02,
            f"n={len(e)}\n{100 * cov:.0f} % inside",
            ha="center",
            va="bottom",
            fontsize=6.5,
        )
    ax.set_ylabel("actual error (km)")
    ax.set_xlabel("confidence level of the place")
    ax.set_title("Does the level mean anything?", loc="left", pad=22)


def fig_confidence(bm, city: pd.DataFrame, metrics: dict, split: str, out_dir):
    fig = plt.figure(figsize=(13.0, 5.6))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], wspace=0.12, hspace=0.75)
    amap = fig.add_subplot(gs[:, 0])
    _map(amap, bm, city, split)
    acov, alev = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    _coverage(acov, metrics)
    _levels(alev, city)
    for ax in (acov, alev):
        ax.spines[["top", "right"]].set_visible(False)
    m = metrics[split]
    _frame(
        fig,
        "Where can we trust a prediction?",
        f"The real site falls inside the predicted 90 % circle for {100 * m['coverage_90']:.0f} % "
        f"of the {len(city)} places ({SPLIT_NAME[split]}), and inside the 80 % circle for "
        f"{100 * m['coverage_80']:.0f} %.",
        "Recommended method. Each place gets a radius (split-conformal on the training places "
        "only; larger where the Ptolemaic manuscripts disagree, the nearest training places "
        "fit badly, the place is new or its identification is uncertain) and a level alta / "
        "media / baja (tertiles of the radius). Suspect places (ringed) are the ones whose error "
        "is far above the rest and deserve a manual check of their identification or coordinates "
        "(src/suspects.py, suspect_places.csv). Circles and prediction-to-site lines are drawn at "
        "true scale (equal-area map, 200 km bar).",
    )
    return _save(fig, out_dir, "4_confidence")
