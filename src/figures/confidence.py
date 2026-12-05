"""
Figure 4: where can we trust a prediction? Per-city confidence against the real sites.

Left: the 90 % circle around the prediction of every miss and of ten well-known cities, green if
the real site is inside and orange if it is not; places on the suspect review list are ringed.
Right: the coverage check (observed share of real sites inside the 80 % / 90 % circles against the
promise) and the error of the places of each confidence level.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from src.figures.basemap import INK, OI, _save, draw_basemap, new_figure, project
from src.figures.clear import FAMOUS, halo, short_name
from src.figures.style import current

INSIDE, OUTSIDE = OI["green"], OI["vermillion"]
LEVEL_COLORS = {"alta": OI["blue"], "media": OI["orange"], "baja": OI["purple"]}
LEVEL_LABELS = {"alta": "high", "media": "medium", "baja": "low"}  # data keep the Spanish codes


def _map(ax, bm, city):
    st = current()
    k = 0.6 if st.paper else 1.0
    draw_basemap(ax, bm, rivers=False, labels=True)
    px, py = project(city.pred_lon.to_numpy(), city.pred_lat.to_numpy())
    tx, ty = project(city.true_lon.to_numpy(), city.true_lat.to_numpy())
    ins = city.inside_90.astype(bool).to_numpy()
    sus = city.suspect.astype(bool).to_numpy()
    show = city.City.isin(FAMOUS).to_numpy() | ~ins
    for i in np.flatnonzero(show):
        col = INSIDE if ins[i] else OUTSIDE
        r = city.radius_90.iloc[i]
        ax.add_patch(Circle((px[i], py[i]), r, fc=col, ec=col, alpha=0.05 if st.paper else 0.08,
                            lw=0))  # fmt: skip
        ax.add_patch(Circle((px[i], py[i]), r, fc="none", ec=col, lw=0.9 * k, alpha=0.9))
        ax.plot([px[i], tx[i]], [py[i], ty[i]], color=col, lw=0.7 * k, zorder=4)
        ax.scatter(px[i], py[i], s=8 * k, marker="+", c=col, lw=0.8 * k, zorder=5)
        ax.scatter(tx[i], ty[i], s=14 * k * k, c=INK, ec="white", lw=0.4 * k, zorder=6)
        name = city.City.iloc[i]
        if name in FAMOUS:
            ax.annotate(
                short_name(name),
                (tx[i], ty[i]),
                xytext=(3, 2) if st.paper else (4, 3),
                textcoords="offset points",
                fontsize=st.font_pt - 0.5 if st.paper else 5.8,
                path_effects=halo(),
                zorder=7,
            )
    ax.scatter(tx[sus], ty[sus], s=80 * k * k, facecolors="none", edgecolors=INK, lw=1.0 * k,
               zorder=7)  # fmt: skip
    for i in np.flatnonzero(sus):
        if st.paper:  # the suspect places are listed in a table of the paper
            break
        ax.annotate(
            city.City.iloc[i].split(" (")[0],
            (tx[i], ty[i]),
            xytext=(6, -8),
            textcoords="offset points",
            fontsize=5.5,
            style="italic",
            path_effects=halo(),
            zorder=8,
        )
    handles = [
            Line2D([], [], color=INSIDE, lw=k, label="90 % circle, real site inside"),
            Line2D([], [], color=OUTSIDE, lw=k, label="90 % circle, real site outside"),
            Line2D([], [], ls="", marker="+", color=INK, label="prediction",
                   **({"ms": 3.5, "mew": 0.5} if st.paper else {})),
            Line2D([], [], ls="", marker="o", ms=4 * k, mfc=INK, mec="white", label="real site"),
            Line2D([], [], ls="", marker="o", ms=8 * k, mfc="none", mec=INK, mew=k,
                   label="suspect place"),
        ]  # fmt: skip
    if st.paper:
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=3)
    else:
        ax.legend(handles=handles, loc="lower right", fontsize=6.5)
    st.panel(
        ax,
        "a",
        f"Ten well-known cities and every miss ({(~ins).sum()} of {len(city)} places), "
        "leave-one-out",
    )


def _coverage(ax, metrics):
    st = current()
    levels = (80, 90)
    width = 0.35
    if st.paper:
        for j, lv in enumerate(levels):
            v = 100 * metrics["loo"][f"coverage_{lv}"]
            ax.bar(j - width / 2, lv, width, color="#d9d9d9", lw=0, zorder=2,
                   label="nominal" if j == 0 else None)  # fmt: skip
            ax.bar(j + width / 2, v, width, color=OI["blue"], lw=0, zorder=3,
                   label="observed" if j == 0 else None)  # fmt: skip
        ax.set_xticks(range(len(levels)))
        ax.set_xticklabels([f"{lv} %" for lv in levels])
        ax.set_xlabel("Radius")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Real sites inside (%)")
        ax.tick_params(axis="x", length=0)
        ax.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.1)
        st.panel(ax, "b", "")
        return
    for j, lv in enumerate(levels):
        ax.bar(
            j - width / 2, lv, width, color="#d9d9d9", zorder=2,
            label="promised" if j == 0 else None,
        )  # fmt: skip
        v = 100 * metrics["loo"][f"coverage_{lv}"]
        ax.bar(
            j + width / 2, v, width, color=OI["blue"], zorder=3,
            label="observed (leave-one-out)" if j == 0 else None,
        )  # fmt: skip
        ax.text(j + width / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7)
        ax.text(
            j - width / 2, lv + 1, f"{lv}", ha="center", va="bottom", fontsize=7, color="#666666"
        )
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
    st = current()
    levels = ["alta", "media", "baja"]
    errs = [city.err_km[city.confidence_level == lv] for lv in levels]
    ticks = [LEVEL_LABELS[lv] for lv in levels]
    if st.paper:
        lw = {"linewidth": 0.5}
        bp = ax.boxplot(errs, tick_labels=ticks, patch_artist=True, widths=0.5,
                        showfliers=True, boxprops=lw, whiskerprops=lw, capprops=lw,
                        medianprops={"linewidth": 0.75, "color": INK},
                        flierprops={"marker": "o", "markersize": 1.8, "markeredgewidth": 0.4,
                                    "markerfacecolor": "none"})  # fmt: skip
        for patch, lv in zip(bp["boxes"], levels, strict=True):
            patch.set_facecolor(LEVEL_COLORS[lv])
            patch.set_alpha(0.5)
        ax.set_ylabel("Leave-one-out error (km)")
        ax.set_xlabel("Confidence level")
        ax.tick_params(axis="x", length=0)
        st.panel(ax, "c", "")
        return
    bp = ax.boxplot(
        errs,
        tick_labels=ticks,
        patch_artist=True,
        widths=0.55,
        showfliers=True,
    )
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


def fig_confidence(bm, city: pd.DataFrame, metrics: dict, out_dir):
    st = current()
    fig = new_figure("4_confidence")
    if st.paper:
        gs = fig.add_gridspec(2, 2, width_ratios=[1.75, 1])
    else:
        gs = fig.add_gridspec(2, 2, width_ratios=[1.7, 1], wspace=0.12, hspace=0.75)
    amap = fig.add_subplot(gs[:, 0])
    _map(amap, bm, city)
    acov, alev = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
    _coverage(acov, metrics)
    _levels(alev, city)
    for ax in (acov, alev):
        ax.spines[["top", "right"]].set_visible(False)
    m = metrics["loo"]
    st.frame(
        fig,
        "Where can we trust a prediction?",
        f"The real site falls inside the predicted 90 % circle for {100 * m['coverage_90']:.0f} % "
        f"of the {len(city)} places (leave-one-out), and inside the 80 % circle for "
        f"{100 * m['coverage_80']:.0f} %.",
        "Best method. Each place gets a radius (split-conformal on the training places "
        "only; larger where the Ptolemaic manuscripts disagree, the nearest training places "
        "fit badly, the place is new or its identification is uncertain) and a level high / "
        "medium / low (tertiles of the radius). Suspect places (ringed) are the ones whose error "
        "is far above the rest and deserve a manual check of their identification or coordinates "
        "(src/suspects.py, suspect_places.csv). Circles and prediction-to-site lines are drawn at "
        "true scale (equal-area map, 200 km bar).",
    )
    return _save(fig, out_dir, "4_confidence")
