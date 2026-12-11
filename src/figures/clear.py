"""
Shared helpers and figure 1 of the plain-language figure set.

1. ``1_the_problem``    what Ptolemy wrote vs where the places really are (this module);
2. ``2_the_correction`` the fitted corrections as a warped grid, its jackknife stability and the
   held-out errors (``src/figures/correction.py``);
3. ``3_how_good``       leave-one-out error of each method (``src/figures/results.py``);
4. ``4_confidence``     per-city confidence circles, coverage check and suspect places
   (``src/figures/confidence.py``);
5. ``5_residuals``      is the remaining error near the floor? (``src/figures/residuals.py``).

The shown methods come from ``best.json``: the baseline (``stats.baseline``), the simple
reference (``reference``: one linear map + prior) and the best method (lowest leave-one-out
error). Errors are always measured on the original 98 cities, so every method is scored on the
same places.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from src.figures.basemap import (
    INK,
    OI,
    _save,
    draw_basemap,
    legend_below,
    new_figure,
    project,
)
from src.figures.style import current
from src.splits import SPLITS

FAMOUS = {
    "Augusta Emerita": ("Augusta Emerita\n(Mérida)", (-6, -4), "right"),
    "Corduba": ("Corduba (Córdoba)", (6, 3), "left"),
    "Hispalis": ("Hispalis (Sevilla)", (-6, 4), "right"),
    "Gades": ("Gades (Cádiz)", (-6, -4), "right"),
    "Carthago Nova": ("Carthago Nova\n(Cartagena)", (6, -4), "left"),
    "Toletum": ("Toletum (Toledo)", (6, 3), "left"),
    "Caesaraugusta": ("Caesaraugusta\n(Zaragoza)", (6, 4), "left"),
    "Tarraco": ("Tarraco\n(Tarragona)", (-6, 6), "right"),
    "Bracara Augusta": ("Bracara Augusta\n(Braga)", (6, 3), "left"),
    "Asturica Augusta": ("Asturica Augusta\n(Astorga)", (6, 3), "left"),
}
ERR_CMAP = LinearSegmentedColormap.from_list(
    "err", ["#2166ac", "#4393c3", "#f4a582", "#d6604d", "#8e0b21"]
)
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]
HALO_PAPER = [pe.withStroke(linewidth=1.2, foreground="white")]


def halo():
    return HALO_PAPER if current().paper else HALO


def short_name(city: str) -> str:
    """Latin name only (paper look), e.g. 'Augusta Emerita'."""
    return FAMOUS[city][0].split("\n")[0].split(" (")[0]


METHOD_COLORS = {
    "raw": "#bdbdbd",
    "baseline": "#8c8c8c",
    "reference": OI["orange"],
    "best": OI["blue"],
}
RAW = {"data": "raw", "model": "raw", "post": "none"}


def _frame(fig, title, subtitle, caption):
    """Title + subtitle just above, and a caption just below, the drawn axes (tight layout)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    boxes = [inv.transform_bbox(a.get_tightbbox(r)) for a in fig.axes]
    top, bottom = max(b.y1 for b in boxes), min(b.y0 for b in boxes)
    left = min(b.x0 for b in boxes)
    h_in = fig.get_figheight()
    fig.text(left, top + 0.36 / h_in, title, ha="left", va="bottom", fontsize=13, fontweight="bold")
    fig.text(left, top + 0.32 / h_in, subtitle, ha="left", va="top", fontsize=9, color="#444444")
    fig.text(
        left,
        bottom - 0.08 / h_in,
        caption,
        ha="left",
        va="top",
        fontsize=7,
        color="#444444",
        wrap=True,
    )


def methods(best: dict[str, Any]) -> dict[str, tuple[dict, str]]:
    """Shown methods: key -> (cell key, plain-language label)."""
    from src.aggregate import label

    return {
        "raw": (RAW, "What Ptolemy wrote"),
        "baseline": (best["baseline"], "Baseline: " + label(best["baseline"])),
        "reference": (best["reference"], "One map for Hispania: " + label(best["reference"])),
        "best": (best["best"], "Best: " + label(best["best"])),
    }


def cell_predictions(cv_dir: str | Path, split: str, key: dict[str, Any]) -> pd.DataFrame:
    """Held-out predictions of one cell (one post-processing); ``split`` is ``"loo"``."""
    if key["data"] == "raw":
        path = Path(cv_dir) / split / "raw" / "predictions.csv"
    else:
        path = Path(cv_dir) / split / key["data"] / key["model"] / "predictions.csv"
    p = pd.read_csv(path)
    return p[p.post == key["post"]]


def method_scores(summary: pd.DataFrame, meth: dict[str, tuple[dict, str]]) -> pd.DataFrame:
    """E98 leave-one-out scores (MAE, median, p90, R²) of each shown method."""
    rows = []
    for name, (key, lab) in meth.items():
        for split in SPLITS:
            m = (summary.split == split) & (summary.eval_set == "E98")
            for k, v in key.items():
                m &= summary[k] == v
            if not m.any():
                continue
            r = summary[m].iloc[0]
            cols = ("mae_km", "median_km", "p90_km", "r2_lat", "r2_lon", "r2_km")
            rows.append(
                {
                    "method": name,
                    "label": lab,
                    "split": split,
                    **{k: key[k] for k in ("data", "model", "post")},
                    **{c: r[c] for c in cols},
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figure 1
def fig_problem(bm, places, out_dir):
    st = current()
    fig = new_figure("1_the_problem")
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.04 if st.paper else 0.12)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fam = places[places.City.isin(FAMOUS)]
    pcol = OI["vermillion"]
    k = 0.45 if st.paper else 1.0

    # (a) Ptolemy's own frame
    a1.scatter(places.Ptolemy_Lon, places.Ptolemy_Lat, s=6 * k, c="#c9c9c9", lw=0, zorder=2)
    a1.scatter(fam.Ptolemy_Lon, fam.Ptolemy_Lat, s=26 * k, c=pcol, ec="white", lw=0.6 * k,
               zorder=3)  # fmt: skip
    for _, r in fam.iterrows():
        _, off, ha = FAMOUS[r.City]
        a1.annotate(
            short_name(r.City),
            (r.Ptolemy_Lon, r.Ptolemy_Lat),
            xytext=(off[0] * (0.6 if st.paper else 1), off[1] * (0.6 if st.paper else 1)),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=st.font_pt if st.paper else 6.5,
            path_effects=halo(),
            zorder=4,
        )
    a1.set_aspect(1 / np.cos(np.radians(40)))
    if st.paper:
        a1.set_xlabel("Ptolemy's longitude (°)")
        a1.set_ylabel("Ptolemy's latitude (°)")
        a1.grid(color="#e6e6e6", lw=0.25)
    else:
        a1.set_xlabel("Ptolemy's longitude (degrees east of the Canary Islands)")
        a1.set_ylabel("Ptolemy's latitude (degrees north)")
        a1.grid(color="#dddddd", lw=0.5)
    a1.spines[["top", "right"]].set_visible(False)
    st.panel(a1, "a", "(a) What Ptolemy wrote (c. 150 AD)")

    # (b) modern map, Ptolemy shifted by the average offset only
    shift_lon = float((places.Modern_Lon - places.Ptolemy_Lon).mean())
    shift_lat = float((places.Modern_Lat - places.Ptolemy_Lat).mean())
    error_panel(
        a2,
        bm,
        places.City,
        places.Ptolemy_Lon + shift_lon,
        places.Ptolemy_Lat + shift_lat,
        places.Modern_Lon,
        places.Modern_Lat,
        pred_label="Ptolemy's position",
        arrow_label="the mistake to correct",
    )
    st.panel(
        a2,
        "b",
        f"(b) Same coordinates on a modern map, only shifted by {abs(shift_lon):.0f}° W "
        f"and {abs(shift_lat):.1f}° S",
    )
    st.frame(
        fig,
        "The problem: Ptolemy's map of Hispania is shifted, stretched and tilted",
        "Read literally, his numbers put Spain about 1,200 km too far east. Even after a shift, "
        "every city is off by a different amount.",
        f"Grey dots: all {len(places)} places of Geography II.4-6 with a known modern site; "
        "highlighted: ten well-known cities. In (b) Ptolemy's coordinates are moved by the average "
        "offset only (no rotation or scaling): the remaining arrows are what the models must "
        "learn. Arrows are drawn at true scale (equal-area map, 200 km bar).",
    )
    return _save(fig, out_dir, "1_the_problem")


def error_panel(
    ax,
    bm,
    city,
    pred_lon,
    pred_lat,
    true_lon,
    true_lat,
    pred_label="predicted position",
    arrow_label="error (true scale)",
    north=True,
    legend=True,
    labels=True,
    under=None,
    city_labels=True,
):
    """
    The style of figure 1b: shaded-relief map, all places as light dots (hollow orange = predicted,
    small grey = real site), the ten well-known cities highlighted (orange = predicted, black =
    real) with an arrow predicted -> real at true scale, 200 km bar. ``under(ax)`` draws extra
    faint layers (e.g. a warped grid) below the dots.
    """
    st = current()
    k = 0.45 if st.paper else 1.0
    pcol, tcol = OI["vermillion"], INK
    draw_basemap(ax, bm, rivers=False, labels=labels, north=north)
    if under is not None:
        under(ax)
    city = pd.Series(np.asarray(city))
    px, py = project(np.asarray(pred_lon, float), np.asarray(pred_lat, float))
    tx, ty = project(np.asarray(true_lon, float), np.asarray(true_lat, float))
    ax.scatter(px, py, s=5 * k, fc="none", ec=pcol, lw=0.4 * (0.75 if st.paper else 1),
               alpha=0.6, zorder=3)  # fmt: skip
    ax.scatter(tx, ty, s=4 * k, c="#555555", lw=0, alpha=0.6, zorder=3)
    fam = np.flatnonzero(city.isin(FAMOUS).to_numpy())
    for i in fam:
        ax.annotate(
            "",
            xy=(tx[i], ty[i]),
            xytext=(px[i], py[i]),
            arrowprops={
                "arrowstyle": "-|>,head_width=0.2,head_length=0.4",
                "color": INK,
                "lw": 0.5 if st.paper else 0.8,
                "shrinkA": 0,
                "shrinkB": 1 if st.paper else 2,
            },
            zorder=4,
        )
    ax.scatter(px[fam], py[fam], s=24 * k, c=pcol, ec="white", lw=0.6 * k, zorder=5)
    ax.scatter(tx[fam], ty[fam], s=24 * k, c=tcol, ec="white", lw=0.6 * k, zorder=5)
    if city_labels:
        for i in fam:
            lab, off, ha = FAMOUS[city.iloc[i]]
            ax.annotate(
                short_name(city.iloc[i])
                if st.paper
                else (lab.replace("\n", " ") if len(lab) < 22 else lab),
                (tx[i], ty[i]),
                xytext=(off[0] * 0.6, off[1] * 0.6) if st.paper else off,
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=st.font_pt if st.paper else 6,
                path_effects=halo(),
                zorder=6,
            )
    if legend:
        ms = 3.5 if st.paper else 5
        legend_below(
            ax.figure,
            ax,
            [
                Line2D([], [], ls="", marker="o", ms=ms, mfc=pcol, mec="white", label=pred_label),
                Line2D([], [], ls="", marker="o", ms=ms, mfc=tcol, mec="white", label="real site"),
                Line2D([], [], color=INK, lw=0.5 if st.paper else 0.8, label=arrow_label),
            ],
            loc="lower right",
            fontsize=7,
        )
