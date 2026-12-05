"""
Figure 0: the data - what kind of place is being predicted, and where.

Modern basemap with every place at its real (modern) site: one marker and colour per place type
(city, river mouth, cape, port); filled = one of the 98 curated cities of the original study,
hollow = added with the expanded catalogue. Islands and duplicates, which are not used, are shown
as small grey crosses. Counts are in the legend.
"""

from __future__ import annotations

import pandas as pd
from matplotlib.lines import Line2D

from src.figures.basemap import (
    INK,
    OI,
    TYPE_LABELS,
    TYPE_MARKERS,
    _draw_geom,
    _save,
    draw_basemap,
    legend_below,
    new_figure,
    project,
    provinces_overlay,
)
from src.figures.style import current

TYPE_COLORS = {
    "city": OI["blue"],
    "river_mouth": OI["sky"],
    "cape": OI["vermillion"],
    "port": OI["purple"],
}
TYPE_SIZE = {"city": 16, "river_mouth": 26, "cape": 30, "port": 32}


def fig_data(bm, places: pd.DataFrame, excluded: pd.DataFrame | None, out_dir):
    st = current()
    fig = new_figure("0_the_data")
    ax = fig.add_subplot()
    draw_basemap(ax, bm, rivers=True, labels=True)
    for region in provinces_overlay(places, bm).values():
        _draw_geom(ax, region, fc="none", ec="#9a9a9a" if st.paper else "#8a8a8a",
                   lw=0.4 if st.paper else 0.6, zorder=2.6)  # fmt: skip
    size = 0.35 if st.paper else 1.0
    lw_scale = 0.6 if st.paper else 1.0
    handles = []
    orig = places.is_original98.astype(bool)
    for t in TYPE_MARKERS:
        sel = places.place_type == t
        if not sel.any():
            continue
        for is_orig in (True, False):
            g = places[sel & (orig == is_orig)]
            if g.empty:
                continue
            x, y = project(g.Modern_Lon.to_numpy(), g.Modern_Lat.to_numpy())
            col = TYPE_COLORS[t]
            ax.scatter(
                x,
                y,
                s=TYPE_SIZE[t] * size,
                marker=TYPE_MARKERS[t],
                fc=col if is_orig else "white",
                ec=INK if is_orig else col,
                lw=(0.5 if is_orig else 1.1) * lw_scale,
                zorder=5 if is_orig else 4,
            )
            what = "of the 98 curated cities" if is_orig else "added"
            if st.paper:
                what = "curated" if is_orig else "added"
            handles.append(
                Line2D(
                    [],
                    [],
                    ls="",
                    marker=TYPE_MARKERS[t],
                    ms=4 if st.paper else 6,
                    mfc=col if is_orig else "white",
                    mec=INK if is_orig else col,
                    mew=(0.5 if is_orig else 1.1) * lw_scale,
                    label=f"{TYPE_LABELS[t]}, {what} ({len(g)})",
                )
            )
    if excluded is not None and len(excluded):
        x, y = project(excluded.Modern_Lon.to_numpy(), excluded.Modern_Lat.to_numpy())
        ax.scatter(x, y, s=16 * size, marker="x", c="#8a8a8a", lw=0.9 * lw_scale, zorder=4)
        n_isl = int(excluded.is_island.astype(bool).sum())
        handles.append(
            Line2D(
                [],
                [],
                ls="",
                marker="x",
                ms=3.5 if st.paper else 5,
                mec="#8a8a8a",
                label=f"not used: {n_isl} islands, {len(excluded) - n_isl} duplicates",
            )
        )
    if st.paper:
        legend_below(fig, ax, handles, ncol=2)
    else:
        ax.legend(handles=handles, loc="lower right", fontsize=7,
                  title=f"{len(places)} places used", title_fontsize=7.5,
                  framealpha=0.92)  # fmt: skip
    counts = places.place_type.value_counts()
    st.frame(
        fig,
        "The data: what is being predicted",
        f"{len(places)} places of Ptolemy's Geography II.4-6 with a known modern site: "
        f"{counts.get('city', 0)} cities, {counts.get('river_mouth', 0)} river mouths, "
        f"{counts.get('cape', 0)} capes and {counts.get('port', 0)} port.",
        "Markers at the real (modern) sites. Filled: the 98 curated cities of the original study "
        "(Müller), the places every error in these figures is measured on. Hollow: places added "
        "from the expanded catalogue, used for training in the 241-place experiments. Grey "
        "outlines: approximate Roman provinces (Baetica, Lusitania, Tarraconensis).",
    )
    return _save(fig, out_dir, "0_the_data")
