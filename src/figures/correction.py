"""
Figure 2: the fitted corrections as Ptolemy's lat/lon grid warped onto modern Iberia.

Top row, one panel per method: the grid of the final map (the jackknife mean of the
leave-one-out maps, ``src/jackknife.py``) with an ellipse at every second grid node showing how
much that corner of the map moves when one place is left out (stable = small, unstable = large;
magnified for visibility). A global map is drawn once over the peninsula; a per-province map is
drawn per province, clipped to it and coloured by province.

Bottom row: the same grids, faint, with the held-out error of each of the 98 cities
(leave-one-out): an arrow from the predicted position to the real site.
"""

from __future__ import annotations

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shapely
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon as MplPolygon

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
    utm_to_map,
)
from src.figures.clear import ERR_CMAP, HALO, _frame, cell_predictions, method_scores
from src.jackknife import load_loo_maps, mean_map, node_spread
from src.model import CENTER
from src.site_prior import to_km

MAGNIFY = 2.0  # jackknife ellipses are drawn this many times larger than they are
SE_CMAP = plt.get_cmap("magma_r")
LONS, LATS = np.arange(2, 22), np.arange(35, 47)  # Ptolemy's degrees covering Hispania
METHOD_LINE = {"baseline": OI["blue"], "recommended": OI["blue"], "province": None}


def _lines():
    """Ptolemy's meridians and parallels as ``(lon, lat, value, kind)`` polylines."""
    lons = [(np.full(200, lo), np.linspace(34, 47, 200), lo, "lon") for lo in LONS]
    lats = [(np.linspace(1, 23, 300), np.full(300, la), la, "lat") for la in LATS]
    return lons + lats


def _frame_df(lon, lat, province):
    return pd.DataFrame({"Ptolemy_Lon": lon, "Ptolemy_Lat": lat, "province": province})


def _groups(model_key, maps, regions, iberia):
    """``[(province, maps, region, colour)]``: one entry for a global map, one per province."""
    if model_key == "linear":
        return [("Unknown", maps, iberia, OI["blue"])]
    return [(p, maps, regions[p], PROV_COLORS[p]) for p in regions]


def _draw_grid(ax, groups, mean, lw_scale=1.0, alpha_scale=1.0, label=False):
    for prov, _, region, col in groups:
        for lon, lat, val, kind in _lines():
            y = mean.predict(_frame_df(lon, lat, prov))
            mx, my = project(y[:, 1], y[:, 0])
            inside = shapely.contains_xy(region, mx, my)
            if not inside.any():
                continue
            major = val % 5 == 0
            ax.plot(
                np.where(inside, mx, np.nan),
                np.where(inside, my, np.nan),
                color=col,
                lw=(1.1 if major else 0.45) * lw_scale,
                alpha=(0.95 if major else 0.7) * alpha_scale,
                zorder=3,
            )
            if label and major and prov == "Unknown":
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
        if prov != "Unknown":
            _draw_geom(ax, region, fc="none", ec=col, lw=0.9, zorder=3.5)


def _ellipse_patch(centre_utm, cov, **kw):
    """Magnified 2-sigma ellipse of a jackknife covariance (UTM km) as a map polygon."""
    w, v = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 40)
    ring = (v * (2 * np.sqrt(np.maximum(w, 0)) * MAGNIFY)) @ np.vstack([np.cos(t), np.sin(t)])
    x, y = utm_to_map(centre_utm + ring.T)
    return MplPolygon(np.column_stack([x, y]), closed=True, **kw)


def _node_spreads(groups):
    """Jackknife spread at the grid nodes inside each group's region."""
    out = []
    lon_g, lat_g = np.meshgrid(LONS[::2], LATS[::2])
    lon_g, lat_g = lon_g.ravel(), lat_g.ravel()
    for prov, maps, region, _ in groups:
        sp = node_spread(maps, _frame_df(lon_g, lat_g, prov))
        mx, my = project(sp["lon"], sp["lat"])
        keep = shapely.contains_xy(region, mx, my)
        centre = to_km(sp["lat"], sp["lon"])
        out += [(centre[i], sp["cov"][i], sp["se_km"][i]) for i in np.flatnonzero(keep)]
    return out


def _arrows(ax, g, norm):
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
            zorder=4,
        )
    ax.scatter(tx, ty, s=5, c=INK, lw=0, zorder=5)


def fig_correction(bm, places, cv_dir, summary, meth, out_dir):
    keys = ["baseline", "recommended", "province"]
    regions = provinces_overlay(places, bm)
    iberia = regions_union(regions)
    scores = method_scores(summary, meth)
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 8.6), gridspec_kw={"wspace": 0.04, "hspace": 0.1})
    err_norm = Normalize(0, 150)
    panels = []
    for key in keys:
        cell = meth[key][0]
        maps = load_loo_maps(cv_dir, cell)
        groups = _groups(cell["model"], maps, regions, iberia)
        panels.append((key, cell, groups, mean_map(maps), _node_spreads(groups)))
    se_max = max(s[2] for p in panels for s in p[4])
    se_norm = Normalize(0, se_max)
    lin = None
    for k, (key, cell, groups, mean, spreads) in enumerate(panels):
        top, bottom = axes[0, k], axes[1, k]
        draw_basemap(top, bm, rivers=False, graticule=False, scalebar=True, north=False)
        draw_basemap(bottom, bm, rivers=False, graticule=False, scalebar=True, north=k == 2)
        _draw_grid(top, groups, mean, label=(k == 0))
        for centre, cov, se in spreads:
            top.add_patch(
                _ellipse_patch(
                    centre,
                    cov,
                    fc=SE_CMAP(se_norm(se)),
                    ec="#333333",
                    lw=0.4,
                    alpha=0.6,
                    zorder=2.5,
                )
            )
        _draw_grid(bottom, groups, mean, lw_scale=0.7, alpha_scale=0.45)
        if cell["model"] == "province_pooled":
            for prov, _, region, col in groups:
                c = region.representative_point()
                top.text(
                    c.x,
                    c.y,
                    prov,
                    ha="center",
                    va="center",
                    fontsize=8,
                    fontweight="bold",
                    color=col,
                    style="italic",
                    zorder=6,
                    path_effects=[pe.withStroke(linewidth=2.5, foreground="white")],
                )
        elif lin is None:
            lin = mean
        g = cell_predictions(cv_dir, "loo", cell)
        g = g[g.is_original98.astype(bool)]
        _arrows(bottom, g, err_norm)
        s = scores[scores.method == key].set_index("split")
        title = meth[key][1].replace(": ", ":\n", 1)
        top.set_title(
            f"{title}\nerror {s.mae_km['loo']:.1f} km (leave-one-out), "
            f"{s.mae_km['spatial']:.1f} km (spatial)",
            loc="left",
            fontsize=8.5,
            color=OI["blue"] if key == "recommended" else INK,
        )
        bottom.set_title(
            f"held-out errors (leave-one-out), R² {s.r2_km['loo']:.3f}", loc="left", fontsize=8
        )
    for ax, cm, norm, lab in (
        (
            axes[0],
            SE_CMAP,
            se_norm,
            f"jackknife s.e. of the corrected position (km)\n"
            f"(ellipses drawn {MAGNIFY:.0f}x larger)",
        ),
        (axes[1], ERR_CMAP, err_norm, "held-out error (km)"),
    ):
        cb = fig.colorbar(
            plt.cm.ScalarMappable(norm=norm, cmap=cm), ax=ax, fraction=0.015, pad=0.01
        )
        cb.set_label(lab, fontsize=7)
    axes[0, 0].legend(
        handles=[
            Line2D([], [], color=OI["blue"], lw=1.1, label="every 5° of Ptolemy's grid"),
            Line2D([], [], color=OI["blue"], lw=0.45, label="every 1°"),
        ],
        loc="lower right",
        fontsize=6.5,
    )
    g = lin.coef_ if lin is not None else None
    facts = ""
    if g is not None:
        scale = g[2, 1]
        tilt = np.degrees(np.arctan2(g[2, 0], g[2, 1] * np.cos(np.radians(CENTER[0]))))
        facts = (
            f"With one map, a degree of Ptolemy's longitude covers {100 * scale:.0f} % of a real "
            f"one and his grid is tilted by about {abs(tilt):.0f}°. "
        )
    _frame(
        fig,
        "How the corrections look: Ptolemy's grid drawn on the modern map",
        "Top: each line is one of Ptolemy's latitudes or longitudes where it really falls; "
        "ellipses show how stable the map is. Bottom: where the held-out cities land.",
        facts
        + "Per-province maps (right) let Baetica, Lusitania and Tarraconensis bend differently. "
        "Grids are the final maps (mean of the leave-one-out fits, before the terrain prior); "
        "ellipses are 2 s.e. of the leave-one-out (jackknife) spread, drawn x2, so a large one "
        "means the map there depends on which few places were used. Arrows go from the "
        "leave-one-out prediction (with the terrain prior when the method uses it) to the real "
        "site, for the original 98 cities, drawn at true scale (equal-area map, 200 km bars). "
        "Province outlines are approximate.",
    )
    return _save(fig, out_dir, "2_the_correction")
