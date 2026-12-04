"""
Four plain-language figures that explain the project at a glance.

1. ``1_the_problem``   what Ptolemy wrote vs where the places really are;
2. ``2_the_correction`` held-out predictions of the baseline, the best method and the
   per-province maps, with arrows to the real sites;
3. ``3_ptolemy_grid``  Ptolemy's latitude/longitude grid warped onto modern Iberia;
4. ``4_how_good``      held-out error (MAE, p90) and R² of each method under random and spatial
   CV, also written as ``method_scores.csv``.

The methods come from the pipeline: the baseline (``stats.baseline``), the best method chosen by
``aggregate`` (``best.json``) and the per-province maps (``figures.per_province``). Errors are
always measured on the original 98 cities, so every method is scored on the same places.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D

from src.figures.basemap import (
    INK,
    OI,
    PROV_COLORS,
    _draw_geom,
    _save,
    draw_basemap,
    project,
    provinces_overlay,
    regions_union,
)

FAMOUS = {
    "EMERITA": ("Emerita Augusta\n(Mérida)", (-6, -4), "right"),
    "CORDUBA": ("Corduba (Córdoba)", (6, 3), "left"),
    "HISPALIS": ("Hispalis (Sevilla)", (-6, 4), "right"),
    "GADIRA": ("Gades (Cádiz)", (-6, -4), "right"),
    "CARTAGO NOVA": ("Carthago Nova\n(Cartagena)", (6, -4), "left"),
    "TOLETUM": ("Toletum (Toledo)", (6, 3), "left"),
    "CAESARAUGUSTA": ("Caesaraugusta\n(Zaragoza)", (6, 4), "left"),
    "TARRACO": ("Tarraco\n(Tarragona)", (-6, 6), "right"),
    "BRACARA AUGUSTA": ("Bracara Augusta\n(Braga)", (6, 3), "left"),
    "ASTURICA AUGUSTA": ("Asturica Augusta\n(Astorga)", (6, 3), "left"),
}
ERR_CMAP = LinearSegmentedColormap.from_list(
    "err", ["#2166ac", "#4393c3", "#f4a582", "#d6604d", "#8e0b21"]
)
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]
METHOD_COLORS = {"raw": "#bdbdbd", "baseline": "#8c8c8c", "province": "#8c8c8c", "best": OI["blue"]}
RAW = {"data": "raw", "model": "raw", "cleaning": "none", "post": "none"}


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


def methods(best: dict[str, Any], params: dict[str, Any]) -> dict[str, tuple[dict, str]]:
    """Shown methods: key -> (cell key, plain-language label)."""
    from src.aggregate import label

    prov = {**params["figures"]["per_province"], "post": best["best"]["post"]}
    return {
        "raw": (RAW, "What Ptolemy wrote"),
        "baseline": (best["baseline"], "Baseline: " + label(best["baseline"])),
        "province": (prov, "Per province: " + label(prov)),
        "best": (best["best"], "Best: " + label(best["best"])),
    }


def cell_predictions(cv_dir: str | Path, split: str, key: dict[str, Any]) -> pd.DataFrame:
    """Held-out predictions of one cell (one post-processing) under one CV."""
    if key["data"] == "raw":
        path = Path(cv_dir) / split / "raw" / "predictions.csv"
    else:
        path = (
            Path(cv_dir) / split / key["data"] / key["model"] / key["cleaning"] / "predictions.csv"
        )
    p = pd.read_csv(path)
    return p[p.post == key["post"]]


def method_scores(summary: pd.DataFrame, meth: dict[str, tuple[dict, str]]) -> pd.DataFrame:
    """E98 scores (MAE, median, p90, R²) of each shown method per CV."""
    rows = []
    for name, (key, lab) in meth.items():
        for split in ("random", "spatial"):
            m = (summary.split == split) & (summary.eval_set == "E98")
            for k, v in key.items():
                m &= summary[k] == v
            if not m.any():
                continue
            r = summary[m].iloc[0]
            rows.append(
                {
                    "method": name,
                    "label": lab,
                    "split": split,
                    **{k: key[k] for k in ("data", "model", "cleaning", "post")},
                    **{
                        c: r[c]
                        for c in ("mae_km", "median_km", "p90_km", "r2_lat", "r2_lon", "r2_km")
                    },
                }
            )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figure 1
def fig_problem(bm, places, out_dir):
    fig = plt.figure(figsize=(11.0, 4.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.12)
    a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fam = places[places.City.isin(FAMOUS)]
    pcol, tcol = OI["vermillion"], INK

    # (a) Ptolemy's own frame
    a1.scatter(places.Ptolemy_Lon, places.Ptolemy_Lat, s=6, c="#c9c9c9", lw=0, zorder=2)
    a1.scatter(fam.Ptolemy_Lon, fam.Ptolemy_Lat, s=26, c=pcol, ec="white", lw=0.6, zorder=3)
    for _, r in fam.iterrows():
        lab, off, ha = FAMOUS[r.City]
        a1.annotate(
            lab.split("\n")[0].split(" (")[0],
            (r.Ptolemy_Lon, r.Ptolemy_Lat),
            xytext=(off[0], off[1]),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=6.5,
            path_effects=HALO,
            zorder=4,
        )
    a1.set_aspect(1 / np.cos(np.radians(40)))
    a1.set_xlabel("Ptolemy's longitude (degrees east of the Canary Islands)")
    a1.set_ylabel("Ptolemy's latitude (degrees north)")
    a1.grid(color="#dddddd", lw=0.5)
    a1.spines[["top", "right"]].set_visible(False)
    a1.set_title("(a) What Ptolemy wrote (c. 150 AD)", loc="left")

    # (b) modern map, Ptolemy shifted by the average offset only
    draw_basemap(a2, bm, rivers=False, labels=True)
    shift_lon = float((places.Modern_Lon - places.Ptolemy_Lon).mean())
    shift_lat = float((places.Modern_Lat - places.Ptolemy_Lat).mean())
    px, py = project(places.Ptolemy_Lon + shift_lon, places.Ptolemy_Lat + shift_lat)
    tx, ty = project(places.Modern_Lon, places.Modern_Lat)
    a2.scatter(px, py, s=5, fc="none", ec=pcol, lw=0.4, alpha=0.6, zorder=3)
    a2.scatter(tx, ty, s=4, c="#555555", lw=0, alpha=0.6, zorder=3)
    fpx, fpy = project(fam.Ptolemy_Lon + shift_lon, fam.Ptolemy_Lat + shift_lat)
    ftx, fty = project(fam.Modern_Lon, fam.Modern_Lat)
    for i in range(len(fam)):
        a2.annotate(
            "",
            xy=(ftx[i], fty[i]),
            xytext=(fpx[i], fpy[i]),
            arrowprops={
                "arrowstyle": "-|>,head_width=0.2,head_length=0.4",
                "color": INK,
                "lw": 0.8,
            },
            zorder=4,
        )
    a2.scatter(fpx, fpy, s=24, c=pcol, ec="white", lw=0.6, zorder=5)
    a2.scatter(ftx, fty, s=24, c=tcol, ec="white", lw=0.6, zorder=5)
    for i, (_, r) in enumerate(fam.iterrows()):
        lab, off, ha = FAMOUS[r.City]
        a2.annotate(
            lab.replace("\n", " ") if len(lab) < 22 else lab,
            (ftx[i], fty[i]),
            xytext=off,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=6,
            path_effects=HALO,
            zorder=6,
        )
    a2.legend(
        handles=[
            Line2D(
                [], [], ls="", marker="o", ms=5, mfc=pcol, mec="white", label="Ptolemy's position"
            ),
            Line2D([], [], ls="", marker="o", ms=5, mfc=tcol, mec="white", label="real site"),
            Line2D([], [], color=INK, lw=0.8, label="the mistake to correct"),
        ],
        loc="lower right",
        fontsize=7,
    )
    a2.set_title(
        f"(b) Same coordinates on a modern map, only shifted by {abs(shift_lon):.0f}° W "
        f"and {abs(shift_lat):.1f}° S",
        loc="left",
    )
    _frame(
        fig,
        "The problem: Ptolemy's map of Hispania is shifted, stretched and tilted",
        "Read literally, his numbers put Spain about 1,200 km too far east. Even after a shift, "
        "every city is off by a different amount.",
        f"Grey dots: all {len(places)} places of Geography II.4-6 with a known modern site; "
        "highlighted: ten well-known cities. In (b) Ptolemy's coordinates are moved by the average "
        "offset only (no rotation or scaling): the remaining arrows are what the models must "
        "learn.",
    )
    return _save(fig, out_dir, "1_the_problem")


# ----------------------------------------------------------------------------- figure 2


# ----------------------------------------------------------------------------- figure 2
def fig_correction(bm, cv_dir, summary, meth, out_dir, split="spatial"):
    keys = ["baseline", "best", "province"]
    scores = method_scores(summary, meth)
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.7), gridspec_kw={"wspace": 0.04})
    norm = Normalize(0, 150)
    for k, (ax, key) in enumerate(zip(axes, keys, strict=True)):
        draw_basemap(ax, bm, rivers=False, labels=k == 0, scalebar=k == 0, north=k == 2)
        g = cell_predictions(cv_dir, split, meth[key][0])
        g = g[g.is_original98.astype(bool) & (g.repeat == g.repeat.min())]
        px, py = project(g.pred_lon.to_numpy(), g.pred_lat.to_numpy())
        tx, ty = project(g.true_lon.to_numpy(), g.true_lat.to_numpy())
        err = g.err_km.to_numpy()
        for i in np.argsort(err):
            ax.annotate(
                "",
                xy=(tx[i], ty[i]),
                xytext=(px[i], py[i]),
                arrowprops={
                    "arrowstyle": "-|>,head_width=0.18,head_length=0.35",
                    "color": ERR_CMAP(norm(err[i])),
                    "lw": 1.1,
                    "shrinkA": 0,
                    "shrinkB": 1.2,
                },
                zorder=3,
            )
        ax.scatter(tx, ty, s=5, c=INK, lw=0, zorder=4)
        s = scores[(scores.method == key) & (scores.split == split)].iloc[0]
        title = meth[key][1].replace(": ", ":\n", 1)
        ax.set_title(
            f"{title}\naverage error {s.mae_km:.1f} km, R² {s.r2_km:.3f}",
            loc="left",
            fontsize=8.5,
            color=OI["blue"] if key == "best" else INK,
        )
    sm = plt.cm.ScalarMappable(norm=norm, cmap=ERR_CMAP)
    cb = fig.colorbar(sm, ax=axes, fraction=0.015, pad=0.01, extend="max")
    cb.set_label("error (km)")
    axes[0].legend(
        handles=[
            Line2D([], [], ls="", marker="o", ms=3, mfc=INK, mec="none", label="real site"),
            Line2D(
                [], [], color=ERR_CMAP(0.6), lw=1, marker=">", ms=3, label="prediction → real site"
            ),
        ],
        loc="lower right",
        fontsize=6.5,
    )
    _frame(
        fig,
        "How we correct it: learn a map from Ptolemy's coordinates to real places",
        "Each arrow starts at the predicted position and ends at the real site: shorter and bluer "
        "is better.",
        f"Predictions for the original 98 cities, each made while its whole region was hidden "
        f"from the model ({split} cross-validation, first of 5 repeats; average errors and R² "
        "(2-D, in km) are the mean over the 5 repeats). Separate province maps fit well where they "
        "have neighbours but can go wrong when a whole region is missing.",
    )
    return _save(fig, out_dir, "2_the_correction")


def _grid_lines():
    lons = [(np.full(200, lo), np.linspace(34, 47, 200), lo, "lon") for lo in range(2, 22)]
    lats = [(np.linspace(1, 23, 300), np.full(300, la), la, "lat") for la in range(35, 47)]
    return lons + lats


def fig_grid(bm, places, out_dir):
    import shapely

    from src.model import CENTER, ProvinceLinear

    regions = provinces_overlay(places, bm)
    iberia = regions_union(regions)
    model = ProvinceLinear(alpha=0.0).fit(places)

    def to_map(coef, lon, lat):
        xd = np.column_stack([np.ones(len(lon)), lat - CENTER[0], lon - CENTER[1]])
        y = xd @ coef
        return project(y[:, 1], y[:, 0])

    # global map: modern lon per Ptolemy lon (scale) and the tilt of Ptolemy's parallels
    g = model.global_  # rows: intercept, d/d ptol_lat, d/d ptol_lon; cols: modern lat, lon
    lon_scale = g[2, 1]
    tilt = np.degrees(np.arctan2(g[2, 0], g[2, 1] * np.cos(np.radians(40))))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.9), gridspec_kw={"wspace": 0.04})
    panels = [
        ("(a) One linear map for all of Hispania", {"all": (model.global_, iberia, OI["blue"])}),
        (
            "(b) One linear map per province",
            {p: (model.coef_[p], regions[p], PROV_COLORS[p]) for p in model.coef_ if p in regions},
        ),
    ]
    for k, (ax, (title, maps)) in enumerate(zip(axes, panels, strict=True)):
        draw_basemap(ax, bm, rivers=False, graticule=False, scalebar=k == 0, north=k == 1)
        for name, (coef, region, col) in maps.items():
            for lon, lat, val, kind in _grid_lines():
                mx, my = to_map(coef, lon, lat)
                inside = shapely.contains_xy(region, mx, my)
                if not inside.any():
                    continue
                major = val % 5 == 0
                ax.plot(
                    np.where(inside, mx, np.nan),
                    np.where(inside, my, np.nan),
                    color=col,
                    lw=1.1 if major else 0.45,
                    alpha=0.95 if major else 0.75,
                    zorder=3,
                )
                if k == 0 and major:  # label Ptolemy's round numbers once
                    j = np.flatnonzero(inside)[0 if kind == "lat" else -1]
                    ax.annotate(
                        f"{val}° {'N' if kind == 'lat' else 'E'}",
                        (mx[j], my[j]),
                        xytext=(-3, 0) if kind == "lat" else (0, -3),
                        textcoords="offset points",
                        ha="right" if kind == "lat" else "center",
                        va="center" if kind == "lat" else "top",
                        fontsize=6.5,
                        color=col,
                        fontweight="bold",
                        path_effects=HALO,
                        zorder=5,
                    )
            if name != "all":
                _draw_geom(ax, region, fc="none", ec=col, lw=0.9, zorder=3.5)
                c = region.representative_point() if name != "Tarraconensis" else None
                cx, cy = (c.x, c.y) if c is not None else project(-2.0, 41.4)
                ax.text(
                    cx,
                    cy,
                    name,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=col,
                    style="italic",
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
                    zorder=6,
                )
        ax.set_title(title, loc="left")
    axes[0].legend(
        handles=[
            Line2D([], [], color=OI["blue"], lw=1.1, label="every 5° of Ptolemy's grid"),
            Line2D([], [], color=OI["blue"], lw=0.45, label="every 1°"),
        ],
        loc="lower right",
        fontsize=6.5,
    )
    _frame(
        fig,
        "How Ptolemy's grid is distorted",
        "Each line is one of Ptolemy's latitudes or longitudes, drawn where it really falls on "
        "the modern map.",
        f"One of Ptolemy's degrees of longitude covers only about {100 * lon_scale:.0f} % of a "
        "real "
        f"one, so his Hispania is stretched east-west, and his grid is tilted by about "
        f"{abs(tilt):.0f}°. Fitting each province on its own (b) lets Baetica, Lusitania and "
        "Tarraconensis bend differently, as if Ptolemy had copied them from different source maps. "
        "Grid labels are Ptolemy's own degrees (longitude east of the Canary Islands). Province "
        "outlines are approximate (built from the places listed in each chapter).",
    )
    return _save(fig, out_dir, "3_ptolemy_grid")


# ----------------------------------------------------------------------------- figure 4
def fig_how_good(summary, meth, out_dir):
    s = method_scores(summary, meth)
    if s.empty:
        return []
    order = [k for k in ("raw", "baseline", "province", "best") if (s.method == k).any()]
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), sharey=True, gridspec_kw={"wspace": 0.08})
    xmax = 175
    for ax, split in zip(axes, ("random", "spatial"), strict=True):
        for i, key in enumerate(order):
            r = s[(s.method == key) & (s.split == split)]
            if r.empty:
                continue
            r = r.iloc[0]
            y = len(order) - 1 - i
            col = METHOD_COLORS[key]
            if r.mae_km > xmax:  # raw coordinates: far off the chart
                ax.barh(y, xmax, color=col, height=0.6, zorder=2)
                ax.text(
                    xmax - 3,
                    y,
                    f"{r.mae_km:,.0f} km  (off the chart)",
                    ha="right",
                    va="center",
                    fontsize=7,
                    color=INK,
                    zorder=3,
                )
                ax.plot(
                    [xmax * 0.3, xmax * 0.32], [y - 0.38, y + 0.38], color="white", lw=3, zorder=3
                )
                continue
            ax.barh(y, r.p90_km, color=col, alpha=0.3, height=0.6, zorder=2)
            ax.barh(y, r.mae_km, color=col, height=0.6, zorder=3)
            ax.text(
                r.mae_km - 2,
                y,
                f"{r.mae_km:.1f}",
                ha="right",
                va="center",
                fontsize=7.5,
                color="white",
                fontweight="bold",
                zorder=4,
            )
            ax.text(
                r.p90_km + 2,
                y,
                f"{r.p90_km:.0f}   R² {r.r2_km:.3f}",
                ha="left",
                va="center",
                fontsize=7,
                color="#555555",
                zorder=4,
            )
        ax.set_xlim(0, xmax)
        ax.set_xlabel("error on the 98 cities (km)")
        ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([meth[k][1].replace(": ", ":\n", 1) for k in order[::-1]], fontsize=7)
    axes[0].set_title("Random CV\nhide random cities, predict them", loc="left", fontsize=9)
    axes[1].set_title(
        "Spatial CV\npredicting a region with no known neighbours", loc="left", fontsize=9
    )
    _frame(
        fig,
        "How good is it",
        "Average held-out error (dark bar), the distance that covers 90 % of cities (light bar) "
        "and R² of the 2-D position.",
        "Each city is predicted by a model that never saw it (5-fold cross-validation, mean of 5 "
        "repeats). Spatial CV = predicting a region with no known neighbours; it is the fairer "
        "test for finding unknown sites, so 'best' is the method with the lowest spatial-CV error. "
        "R² = share of the variance of the real positions (in km) explained; the raw coordinates "
        "have a negative R² because they are 1,200 km off.",
    )
    s.to_csv(Path(out_dir) / "method_scores.csv", index=False)
    return _save(fig, out_dir, "4_how_good")
