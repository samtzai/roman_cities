"""
Figure 2 and 2b: what the corrections do.

``2_the_correction`` - one panel per method (baseline, one linear map + prior, best), in the
style of figure 1b: the leave-one-out prediction of every place (hollow orange) and its real site
(grey), the ten well-known cities highlighted with an arrow from the prediction to the real site
at true scale, and Ptolemy's lat/lon grid as warped by the method, very faint, behind (one grid
for a global map, one per province, clipped and coloured, for a per-province map).

``2b_the_grid`` - the same grids, drawn clearly, with the jackknife ~95 % region of the corrected
position at every second grid node (from the leave-one-out maps, ``src/jackknife.py``), drawn at
true map scale: where the map is stable and where it depends on a few places.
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
    legend_below,
    new_figure,
    project,
    provinces_overlay,
    regions_union,
    utm_to_map,
)
from src.figures.clear import ERR_CMAP, cell_predictions, error_panel, halo, method_scores
from src.figures.style import current
from src.jackknife import load_loo_maps, mean_map, node_spread
from src.model import CENTER
from src.site_prior import to_km

# radius of the jackknife ellipse in standard errors: sqrt(chi2_2(0.95)), the 95 % region of a
# 2-D normal (2 s.e. would hold only 86 %); drawn at true scale (no magnification)
K95 = 2.4477
SE_CMAP = plt.get_cmap("magma_r")
LONS, LATS = np.arange(2, 22), np.arange(35, 47)  # Ptolemy's degrees covering Hispania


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


def _draw_grid(ax, groups, mean, lw_scale=1.0, alpha_scale=1.0, label=False, outline_alpha=1.0):
    st = current()
    outline_lw = 0.5 if st.paper else 0.9
    lw_scale *= 0.6 if st.paper else 1.0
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
                    fontsize=st.font_pt if st.paper else 6.5,
                    color=col,
                    fontweight="normal" if st.paper else "bold",
                    path_effects=halo(),
                    zorder=5,
                )
        if prov != "Unknown":
            _draw_geom(ax, region, fc="none", ec=col, lw=outline_lw, zorder=2.9,
                       alpha=outline_alpha)  # fmt: skip


def _ellipse_patch(centre_utm, cov, **kw):
    """95 % ellipse of a jackknife covariance (UTM km) as a map polygon, at true scale."""
    w, v = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, 40)
    ring = (v * (K95 * np.sqrt(np.maximum(w, 0)))) @ np.vstack([np.cos(t), np.sin(t)])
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


def _panels(places, cv_dir, meth, keys, bm):
    regions = provinces_overlay(places, bm)
    iberia = regions_union(regions)
    out = []
    for key in keys:
        cell = meth[key][0]
        maps = load_loo_maps(cv_dir, cell)
        out.append((key, cell, _groups(cell["model"], maps, regions, iberia), mean_map(maps)))
    return out


def _title(ax, meth, key, s, letter=None):
    name, method = meth[key][1].split(": ", 1)
    current().panel(
        ax,
        letter,
        f"{name}: {method}\nleave-one-out error {s.mae_km:.1f} km (98 cities)",
        fontsize=8.5,
        color=OI["blue"] if key == "best" else INK,
        fontweight="bold" if key == "best" else "normal",
    )


def _scores(summary, meth):
    sc = method_scores(summary, meth)
    return {k: sc[(sc.method == k) & (sc.split == "loo")].iloc[0] for k in sc.method.unique()}


KEYS = ["baseline", "reference", "best"]


def fig_correction(bm, places, cv_dir, summary, meth, out_dir):
    st = current()
    panels = _panels(places, cv_dir, meth, KEYS, bm)
    scores = _scores(summary, meth)
    fig = new_figure("2_the_correction")
    axes = fig.subplots(1, 3, gridspec_kw={"wspace": 0.0 if st.paper else 0.03})
    for k, (key, cell, groups, mean) in enumerate(panels):
        g = cell_predictions(cv_dir, "loo", cell).set_index("City").loc[places.City].reset_index()

        def under(ax, groups=groups, mean=mean):
            _draw_grid(ax, groups, mean, lw_scale=0.6, alpha_scale=0.3, outline_alpha=0.5)

        error_panel(
            axes[k],
            bm,
            g.City,
            g.pred_lon,
            g.pred_lat,
            g.true_lon,
            g.true_lat,
            pred_label="predicted (leave-one-out)",
            arrow_label="remaining error" if st.paper else "remaining error (true scale)",
            north=k == 2,
            legend=k == 0,
            labels=k == 0,
            under=under,
            city_labels=not st.paper,  # paper: the cities are named in figure 1
        )
        _title(axes[k], meth, key, scores[key], "abc"[k])
    st.frame(
        fig,
        "The correction: where each method puts the cities it has not seen",
        "Each place is predicted by a map fitted on all the other places (leave-one-out); arrows "
        "go from that prediction to the real site.",
        "Hollow orange: leave-one-out prediction of every place; grey: real sites; highlighted: "
        "the ten well-known cities of figure 1, whose arrows are drawn at true scale (equal-area "
        "map, 200 km bar). Faint lines: Ptolemy's lat/lon grid as warped by the method (one grid "
        "for a single map; for per-province maps one grid per province, in the province colour, "
        "clipped to its approximate outline). Errors in the titles are the mean over the 98 "
        "curated cities.",
    )
    return _save(fig, out_dir, "2_the_correction")


def fig_grid(bm, places, cv_dir, summary, meth, out_dir):
    st = current()
    panels = _panels(places, cv_dir, meth, KEYS, bm)
    scores = _scores(summary, meth)
    spreads = [_node_spreads(p[2]) for p in panels]
    se_norm = Normalize(0, max(s[2] for sp in spreads for s in sp))
    fig = new_figure("2b_the_grid")
    axes = fig.subplots(1, 3, gridspec_kw={"wspace": 0.0 if st.paper else 0.03})
    lin = None
    for k, ((key, cell, groups, mean), sp) in enumerate(zip(panels, spreads, strict=True)):
        ax = axes[k]
        draw_basemap(ax, bm, rivers=False, graticule=False, north=k == 2)
        _draw_grid(ax, groups, mean, label=(k == 0))
        for centre, cov, se in sp:
            ax.add_patch(
                _ellipse_patch(
                    centre, cov, fc=SE_CMAP(se_norm(se)), ec="#333333",
                    lw=0.3 if st.paper else 0.4, alpha=0.7, zorder=3.6,
                )
            )  # fmt: skip
        if cell["model"] == "province_pooled":
            for prov, _, region, col in groups:
                c = region.representative_point()
                ax.text(
                    c.x, c.y, prov, ha="center", va="center",
                    fontsize=st.font_pt if st.paper else 8,
                    fontweight="normal" if st.paper else "bold",
                    color=col, style="italic", zorder=6,
                    path_effects=[pe.withStroke(linewidth=1.2 if st.paper else 2.5,
                                                foreground="white")],
                )  # fmt: skip
        elif lin is None:
            lin = mean
        _title(ax, meth, key, scores[key], "abc"[k])
    if st.paper:
        cb = fig.colorbar(plt.cm.ScalarMappable(norm=se_norm, cmap=SE_CMAP), ax=axes,
                          fraction=0.015, pad=0.005, aspect=25, shrink=0.8)  # fmt: skip
        cb.outline.set_linewidth(0.4)
        cb.ax.tick_params(width=0.4, length=2)
        cb.set_label("Jackknife s.e. (km)")
    else:
        cb = fig.colorbar(
            plt.cm.ScalarMappable(norm=se_norm, cmap=SE_CMAP), ax=axes, fraction=0.012, pad=0.01
        )
        cb.set_label("jackknife s.e. of the corrected position (km)", fontsize=7)
    major_lw, minor_lw = (0.66, 0.27) if st.paper else (1.1, 0.45)
    legend_below(
        fig,
        axes[0],
        [
            Line2D([], [], color=OI["blue"], lw=major_lw, label="every 5° of Ptolemy's grid"),
            Line2D([], [], color=OI["blue"], lw=minor_lw, label="every 1°"),
            MplPolygon(
                [[0, 0]], fc=SE_CMAP(0.5), ec="#333333", lw=0.4, alpha=0.7,
                label="jackknife 95 % region" if st.paper
                else "jackknife ~95 % region,\ndrawn at true scale",
            ),
        ],
        loc="lower right",
        fontsize=6.5,
    )  # fmt: skip
    facts = ""
    if lin is not None:
        g = lin.coef_
        tilt = np.degrees(np.arctan2(g[2, 0], g[2, 1] * np.cos(np.radians(CENTER[0]))))
        facts = (
            f"With one map, a degree of Ptolemy's longitude covers {100 * g[2, 1]:.0f} % of a "
            f"real one and his grid is tilted by about {abs(tilt):.0f}°. "
        )
    st.frame(
        fig,
        "Ptolemy's grid on the modern map, and how stable it is",
        "Each line is one of Ptolemy's latitudes or longitudes where the method puts it; "
        "ellipses show how much the map moves when a single place is left out.",
        facts + "Per-province maps let Baetica, Lusitania and Tarraconensis bend differently. "
        "Grids are the final maps (mean of the leave-one-out fits, before the terrain prior). "
        "Ellipses: ~95 % region of the leave-one-out (jackknife) spread at every second grid "
        "node, drawn at true scale (200 km bar) - small almost everywhere, large where a "
        "province map rests on few places. Province outlines are approximate.",
    )
    return _save(fig, out_dir, "2b_the_grid")
