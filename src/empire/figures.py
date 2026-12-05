"""
Stage ``empire_figures``: the figures of the empire-wide extension (same style as ``src/figures``).

0 the data (place types, region colours); 1 coverage (what is modelled and what is left out);
2 the correction (baseline vs best, six regions) and 2d (best, every region); 2a the error map;
2b the warped Ptolemy grid with true-size jackknife ellipses; 3 how good (error per region);
4 per-place confidence (reliability, coverage per region, confidence map).

Every map panel uses the LAEA projection of its region (true scale, a scale bar in km).

    python3 -m src.empire.figures --cv-dir outputs/empire/cv --reports outputs/empire/reports \\
        --output-dir outputs/empire/figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.patheffects as pe

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Ellipse, Polygon  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from shapely.geometry import MultiPoint, box, shape  # noqa: E402

from src.empire.model import EmpireAffine, average_models  # noqa: E402
from src.empire.projection import Laea  # noqa: E402
from src.figures.basemap import (  # noqa: E402
    CONF_COLORS,
    INK,
    LAND_BASE,
    OI,
    SEA,
    STYLE,
    TYPE_LABELS,
    TYPE_MARKERS,
    _save,
)
from src.site_prior import LAND_FILE  # noqa: E402
from src.utils.io import read_json  # noqa: E402
from src.utils.params import load_params  # noqa: E402

HULL_KM = 100.0  # the warped grid is drawn this far around the sites
HALO = [pe.withStroke(linewidth=2.0, foreground="white")]
ERR_CMAP = LinearSegmentedColormap.from_list(
    "err", ["#2166ac", "#4393c3", "#f4a582", "#d6604d", "#8e0b21"]
)
REGION_COLORS = [
    OI["blue"],
    OI["vermillion"],
    OI["green"],
    OI["orange"],
    OI["purple"],
    OI["sky"],
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#1f3a93",
    "#a6761d",
]
# well-known places (catalogue name -> label), shown on the maps when they are in the region
FAMOUS = {
    "Roma": "Roma",
    "Athenai": "Athenae",
    "Alexandreia [4.05.09.03]": "Alexandria",
    "Karchedon": "Carthago",
    "Lugdunum Metropolis": "Lugdunum",
    "Londinium": "Londinium",
    "Colonia Agrippinensis": "Colonia",
    "Thessalonike": "Thessalonica",
    "Byzanz": "Byzantium",
    "Ephesos": "Ephesus",
    "Damaskos": "Damascus",
    "Hierosolyma bzw. Aelia Capitolina": "Jerusalem",
    "Neapolis [3.01.06.10]": "Neapolis",
    "Mediolanium": "Mediolanum",
    "Hispalis": "Hispalis",
    "Corduba": "Corduba",
    "Caesaraugusta": "Caesaraugusta",
    "Tarraco": "Tarraco",
    "Carthago Nova": "Carthago Nova",
    "Augusta Emerita": "Emerita",
    "Gades": "Gades",
    "Lutetia": "Lutetia",
    "Augusta Treverorum": "Augusta Treverorum",
    "Narbo": "Narbo",
    "Massilia": "Massilia",
    "Syrakusai": "Syracusae",
    "Korinthos": "Corinthus",
    "Panormos [3.04.03.09]": "Panormus",
    "Eboracum, Legio VI Victrix": "Eboracum",
    "Vindobona": "Vindobona",
    "Singidunum": "Singidunum",
    "Sardike": "Serdica",
    "Berytos": "Berytus",
    "Ravenna": "Ravenna",
    "Aquileia": "Aquileia",
    "Tomi": "Tomis",
    "Icosium": "Icosium",
    "Augusta Vindelicorum": "Augusta Vind.",
}


# ----------------------------------------------------------------------------- basemap
class Basemap:
    """Natural Earth land (lon/lat) drawn in any LAEA projection."""

    def __init__(self, land_path: str | Path) -> None:
        feats = json.loads(Path(land_path).read_text())["features"]
        self.geoms = [shape(f["geometry"]) for f in feats]

    @classmethod
    def from_cache(cls, cache_dir: str) -> Basemap:
        return cls(Path(cache_dir) / LAND_FILE)

    def draw(self, ax, proj: Laea, bbox, lw: float = 0.5) -> None:
        """Fill the land inside ``bbox`` (lon_min, lat_min, lon_max, lat_max) on ``ax``."""
        clip = box(*bbox)
        for g in self.geoms:
            g = g.intersection(clip)
            if g.is_empty:
                continue
            for p in getattr(g, "geoms", [g]):
                if p.geom_type != "Polygon":
                    continue
                xy = proj.forward(
                    np.array(p.exterior.coords)[:, 1], np.array(p.exterior.coords)[:, 0]
                )
                ax.add_patch(Polygon(xy, closed=True, fc=LAND_BASE, ec="#a39e91", lw=lw, zorder=1))


def _extent(proj: Laea, bbox) -> tuple[float, float, float, float]:
    lon0, lat0, lon1, lat1 = bbox
    lon = np.concatenate(
        [
            np.linspace(lon0, lon1, 50),
            np.full(50, lon1),
            np.linspace(lon1, lon0, 50),
            np.full(50, lon0),
        ]
    )
    lat = np.concatenate(
        [
            np.full(50, lat0),
            np.linspace(lat0, lat1, 50),
            np.full(50, lat1),
            np.linspace(lat1, lat0, 50),
        ]
    )
    xy = proj.forward(lat, lon)
    return xy[:, 0].min(), xy[:, 0].max(), xy[:, 1].min(), xy[:, 1].max()


def _graticule(ax, proj: Laea, bbox, step: float, labels: bool = True) -> None:
    """Light lon/lat lines every ``step`` degrees, labelled where they leave the axes."""
    lon0, lat0, lon1, lat1 = bbox
    xa, xb = ax.get_xlim()
    ya, yb = ax.get_ylim()
    lons = np.arange(np.ceil(lon0 / step) * step, lon1 + 1e-9, step)
    lats = np.arange(np.ceil(lat0 / step) * step, lat1 + 1e-9, step)
    la, lo = np.linspace(lat0, lat1, 200), np.linspace(lon0, lon1, 200)
    for lon in lons:
        xy = proj.forward(la, np.full_like(la, lon))
        ax.plot(xy[:, 0], xy[:, 1], c="#9fb2c0", lw=0.35, zorder=2)
        inside = (xy[:, 1] > ya) & (xy[:, 1] < yb) & (xy[:, 0] > xa) & (xy[:, 0] < xb)
        if labels and inside.any():
            i = np.argmin(np.where(inside, xy[:, 1], np.inf))
            ax.text(
                xy[i, 0],
                ya,
                f"{abs(lon):g}°{'E' if lon >= 0 else 'W'}",
                fontsize=5.5,
                ha="center",
                va="top",
                color="#555555",
                clip_on=False,
            )
    for lat in lats:
        xy = proj.forward(np.full_like(lo, lat), lo)
        ax.plot(xy[:, 0], xy[:, 1], c="#9fb2c0", lw=0.35, zorder=2)
        inside = (xy[:, 1] > ya) & (xy[:, 1] < yb) & (xy[:, 0] > xa) & (xy[:, 0] < xb)
        if labels and inside.any():
            i = np.argmin(np.where(inside, xy[:, 0], np.inf))
            ax.text(
                xa,
                xy[i, 1],
                f"{lat:g}°N",
                fontsize=5.5,
                ha="right",
                va="center",
                color="#555555",
                clip_on=False,
            )


def _scale_bar(ax, km: float, loc: tuple[float, float] = (0.04, 0.05)) -> None:
    """Scale bar of ``km`` kilometres (the axes are in km, equal aspect: true scale)."""
    xa, xb = ax.get_xlim()
    ya, yb = ax.get_ylim()
    x, y = xa + loc[0] * (xb - xa), ya + loc[1] * (yb - ya)
    ax.plot([x, x + km], [y, y], c=INK, lw=2.2, solid_capstyle="butt", zorder=9)
    ax.text(
        x + km / 2,
        y + 0.012 * (yb - ya),
        f"{km:g} km",
        ha="center",
        va="bottom",
        fontsize=6,
        zorder=9,
        path_effects=HALO,
    )


def new_panel(ax, bm: Basemap, proj: Laea, bbox, step: float, km: float, labels: bool = True):
    """Prepare an axes: land, sea, graticule, scale bar, equal aspect in km."""
    x0, x1, y0, y1 = _extent(proj, bbox)
    ax.set_facecolor(SEA)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    bm.draw(ax, proj, (bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2))
    _graticule(ax, proj, bbox, step, labels)
    _scale_bar(ax, km)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)


def _caption(fig, text: str, y: float = 0.005) -> None:
    fig.text(0.01, y, text, ha="left", va="top", fontsize=7.5, color="#444444", wrap=True)


def _title(fig, title: str, subtitle: str, y: float = 0.995) -> None:
    fig.text(0.01, y, title, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.text(0.01, y - 0.034, subtitle, ha="left", va="top", fontsize=9, color="#444444")


def _aspect(proj: Laea, bbox) -> float:
    x0, x1, y0, y1 = _extent(proj, bbox)
    return (x1 - x0) / (y1 - y0)


def packed_axes(fig_rows: list[list], height: float = 3.3, extra: float = 1.7):
    """
    Axes of region panels packed row by row: equal height, width = aspect of each region.

    ``fig_rows`` is a list of rows, each a list of ``regions.csv`` rows. Returns
    ``(fig, [[ax, ...], ...])``.
    """
    asp = [[_aspect(Laea(r.lat0, r.lon0), _panel_bbox(r)) for r in row] for row in fig_rows]
    width = max(sum(a) for a in asp) * height + 0.15 * max(len(a) for a in asp)
    fig = plt.figure(figsize=(width, (height + 0.45) * len(fig_rows) + extra))
    outer = fig.add_gridspec(
        len(fig_rows),
        1,
        hspace=0.18,
        left=0.01,
        right=0.99,
        top=1 - 1.05 / fig.get_figheight(),
        bottom=0.55 / fig.get_figheight(),
    )
    axes = []
    for i, a in enumerate(asp):
        inner = outer[i].subgridspec(1, len(a), width_ratios=a, wspace=0.04)
        axes.append([fig.add_subplot(inner[0, j]) for j in range(len(a))])
    return fig, axes


def _rows_of(regions: pd.DataFrame, ids: list[str], per_row: int) -> list[list]:
    rows = list(regions.set_index("region_id").loc[ids].reset_index().itertuples())
    return [rows[i : i + per_row] for i in range(0, len(rows), per_row)]


def region_order(regions: pd.DataFrame) -> list[str]:
    """Region ids by decreasing number of places."""
    return regions.sort_values("n_places", ascending=False).region_id.tolist()


def region_colors(regions: pd.DataFrame) -> dict[str, str]:
    return {r: REGION_COLORS[i % len(REGION_COLORS)] for i, r in enumerate(region_order(regions))}


def _panel_bbox(row) -> tuple[float, float, float, float]:
    return (row.lon_min, row.lat_min, row.lon_max, row.lat_max)


def _step(bbox) -> float:
    span = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
    return 1.0 if span <= 8 else 2.0 if span <= 16 else 5.0


def _nice_km(bbox, lat: float) -> float:
    width = (bbox[2] - bbox[0]) * 111.2 * np.cos(np.radians(lat))
    return float(min([50, 100, 200, 250, 500, 1000], key=lambda k: abs(k - width / 5)))


# ----------------------------------------------------------------------------- helpers
def cell_preds(preds: pd.DataFrame, cell: dict) -> pd.DataFrame:
    """Held-out predictions of one cell, indexed by place name."""
    g = preds[(preds.model == cell["model"]) & (preds.post == cell["post"])]
    return g.set_index("City")


def _arrows(ax, proj: Laea, g: pd.DataFrame, color: str, hi: set[str], lw: float = 0.0035) -> None:
    """Arrows predicted -> real site in km (true scale); ``hi`` = highlighted names."""
    p = proj.forward(g.pred_lat, g.pred_lon)
    t = proj.forward(g.true_lat, g.true_lon)
    ax.quiver(
        p[:, 0],
        p[:, 1],
        t[:, 0] - p[:, 0],
        t[:, 1] - p[:, 1],
        angles="xy",
        scale_units="xy",
        scale=1,
        width=lw,
        color=color,
        alpha=0.55,
        zorder=4,
        headwidth=3.2,
        headlength=4,
    )
    ax.scatter(*t.T, s=3.5, c="#555555", alpha=0.45, lw=0, zorder=3)
    ax.scatter(*p.T, s=4.5, c=color, lw=0, zorder=5)
    for name in hi & set(g.index):
        i = list(g.index).index(name)
        ax.scatter(*t[i], s=14, c=INK, zorder=7)
        ax.scatter(*p[i], s=14, c=color, ec="white", lw=0.4, zorder=7)


def _labels(ax, proj: Laea, g: pd.DataFrame, names: list[str]) -> None:
    for name in names:
        r = g.loc[name]
        x, y = proj.forward(np.array([r.true_lat]), np.array([r.true_lon]))[0]
        ax.annotate(
            FAMOUS[name],
            (x, y),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=5.5,
            color=INK,
            zorder=8,
            path_effects=HALO,
        )


def _famous_in(g: pd.DataFrame, limit: int = 6) -> list[str]:
    return [n for n in g.index if n in FAMOUS][:limit]


def _region_panel(ax, bm, row, g, color, title, hi_color=None, km=None) -> None:
    proj, bbox = Laea(row.lat0, row.lon0), _panel_bbox(row)
    new_panel(ax, bm, proj, bbox, _step(bbox), km or _nice_km(bbox, row.lat0), labels=False)
    names = _famous_in(g)
    _arrows(ax, proj, g, color, set(names))
    _labels(ax, proj, g, names)
    ax.set_title(title, loc="left", fontsize=8, pad=3)


def _mae_title(row, base: pd.DataFrame, other: pd.DataFrame, label: str) -> str:
    b = base[base.region_id == row.region_id].err_km.mean()
    o = other[other.region_id == row.region_id].err_km.mean()
    return f"{row.region} (n={row.n_places})\n{label}: {o:.0f} km" + (
        f"   (baseline {b:.0f} km)" if label != "baseline" else ""
    )


# ----------------------------------------------------------------------------- figure 0
def fig_data(bm, places, raw, regions, out):
    """Map of all identified places: modelled (colour = region, marker = type) and left out."""
    colors = region_colors(regions)
    proj, bbox = Laea(40.0, 18.0), (-11, 27, 49, 60)
    fig, ax = plt.subplots(figsize=(13, 7.6))
    new_panel(ax, bm, proj, bbox, 10, 500)
    left = raw[~raw.City.isin(places.City)]
    xy = proj.forward(left.Modern_Lat, left.Modern_Lon)
    ax.scatter(*xy.T, s=7, c="#9a9a9a", marker="o", lw=0, alpha=0.7, zorder=3)
    for t, mk in TYPE_MARKERS.items():
        for r, col in colors.items():
            g = places[(places.place_type == t) & (places.region_id == r)]
            if g.empty:
                continue
            xy = proj.forward(g.Modern_Lat, g.Modern_Lon)
            solid = (g.confidence != "uncertain").to_numpy()
            ax.scatter(*xy[solid].T, s=11, c=col, marker=mk, lw=0.2, ec="white", zorder=5)
            ax.scatter(*xy[~solid].T, s=11, fc="none", marker=mk, lw=0.7, ec=col, zorder=5)
    for _, r in regions.iterrows():
        x, y = proj.forward(np.array([r.lat0]), np.array([r.lon0]))[0]
        ax.text(
            x,
            y,
            r.region,
            fontsize=6.5,
            ha="center",
            va="center",
            color=colors[r.region_id],
            fontweight="bold",
            zorder=8,
            path_effects=HALO,
            alpha=0.0,
        )
    h1 = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc=colors[r.region_id],
            mec="white",
            ms=6,
            label=f"{r.region} ({r.n_places})",
        )
        for r in regions.sort_values("n_places", ascending=False).itertuples()
    ]
    h2 = [
        Line2D(
            [],
            [],
            marker=m,
            ls="",
            mfc="#444444",
            mec="white",
            ms=6,
            label=f"{TYPE_LABELS[t]} ({(places.place_type == t).sum()})",
        )
        for t, m in TYPE_MARKERS.items()
    ]
    h2 += [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="none",
            mec="#444444",
            ms=6,
            label="uncertain identification",
        ),
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="#9a9a9a",
            mec="none",
            ms=5,
            alpha=0.7,
            label=f"identified, not modelled ({len(left)})",
        ),
    ]
    leg1 = ax.legend(
        handles=h1,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        title="Region (places)",
        fontsize=7,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=h2, loc="lower left", bbox_to_anchor=(1.01, 0.0), title="Place type", fontsize=7
    )
    ax.set_title(
        f"The data: {len(places)} identified places in {len(regions)} regions of the Roman Empire",
        loc="left",
        fontsize=13,
        pad=8,
    )
    return _save(fig, out, "0_the_data")


# ----------------------------------------------------------------------------- figure 1
def fig_coverage(raw, places, out):
    """Places per province by identification confidence; excluded provinces in grey."""
    keep = set(places.province)
    order = (
        raw.groupby(["region_id", "province"])
        .size()
        .rename("n")
        .reset_index()
        .assign(modelled=lambda d: d.province.isin(keep))
        .sort_values(["modelled", "region_id", "n"], ascending=[False, True, False])
    )
    fig, ax = plt.subplots(figsize=(9, 0.17 * len(order) + 1.6))
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for conf in ("certain", "probable", "uncertain"):
        n = np.array(
            [((raw.province == p) & (raw.confidence == conf)).sum() for p in order.province]
        )
        col = [CONF_COLORS[conf] if m else "#bdbdbd" for m in order.modelled]
        ax.barh(
            y,
            n,
            left=left,
            color=col,
            height=0.75,
            ec="white",
            lw=0.3,
            alpha={"certain": 1.0, "probable": 0.7, "uncertain": 0.4}[conf],
        )
        left += n
    ax.set_yticks(
        y, [f"{p}  [{r}]" for p, r in zip(order.province, order.region_id, strict=True)], fontsize=6
    )
    k = int(order.modelled.sum())
    ax.axhline(y[k - 1] - 0.5, c=INK, lw=0.8, ls="--")
    ax.text(
        ax.get_xlim()[1] * 0.98,
        y[k - 1] + 0.6,
        f"modelled: {k} provinces, {len(places)} places",
        ha="right",
        fontsize=7,
    )
    ax.text(
        ax.get_xlim()[1] * 0.98,
        y[k - 1] - 1.6,
        "left out (outside the Empire or region too small)",
        ha="right",
        fontsize=7,
        color="#666666",
    )
    ax.set_xlabel("identified places")
    ax.spines[["top", "right"]].set_visible(False)
    h = [
        Line2D([], [], marker="s", ls="", mfc=CONF_COLORS[c], mec="none", ms=7, alpha=a, label=c)
        for c, a in (("certain", 1.0), ("probable", 0.7), ("uncertain", 0.4))
    ]
    ax.legend(handles=h, loc="lower right", title="identification")
    ax.set_title(
        "Coverage: which parts of the oikoumene have enough identified places",
        loc="left",
        fontsize=11,
    )
    return _save(fig, out, "1_coverage")


# ----------------------------------------------------------------------------- figure 2
SHOWN = ["EU02", "EU03", "EU06", "EU10", "AS01", "AS04"]  # regions of the comparison figure


def _legend_footer(fig, handles, ncol) -> None:
    fig.legend(handles=handles, loc="lower center", ncol=ncol, bbox_to_anchor=(0.5, 0.0))


def _suptitle(fig, title: str, subtitle: str = "") -> None:
    h = fig.get_figheight()
    fig.text(0.01, 1 - 0.12 / h, title, ha="left", va="top", fontsize=13, fontweight="bold")
    if subtitle:
        fig.text(0.01, 1 - 0.5 / h, subtitle, ha="left", va="top", fontsize=9, color="#444444")


def fig_correction(bm, regions, preds, best, out):
    """Baseline (top) vs best method (bottom) in six regions: arrows predicted -> real site."""
    base, bst = cell_preds(preds, best["baseline"]), cell_preds(preds, best["best"])
    rows = _rows_of(regions, SHOWN, len(SHOWN))
    fig, axes = packed_axes(rows * 2, height=3.2)
    for i, (g, color, label) in enumerate(
        [(base, "#E69F00", "baseline"), (bst, OI["blue"], "best")]
    ):
        for ax, r in zip(axes[i], rows[0], strict=True):
            gg = g[g.region_id == r.region_id]
            _region_panel(ax, bm, r, gg, color, _mae_title(r, base, g, label))
    h = [
        Line2D([], [], marker="o", ls="", mfc="#E69F00", ms=5, label="baseline prediction"),
        Line2D([], [], marker="o", ls="", mfc=OI["blue"], ms=5, label="best-method prediction"),
        Line2D([], [], marker="o", ls="", mfc="#555555", ms=4, label="real site"),
        Line2D([], [], marker="o", ls="", mfc=INK, ms=6, label="well-known city"),
    ]
    _legend_footer(fig, h, 4)
    _suptitle(
        fig,
        "The correction: where each method puts the places it has not seen",
        f"Top: {best['baseline_label']} (one map for the empire). Bottom: {best['best_label']}. "
        "Leave-one-site-out; arrows at true scale in each region's LAEA projection.",
    )
    return _save(fig, out, "2_the_correction")


def fig_all_regions(bm, regions, preds, best, out):
    """The best method in every region (one panel each)."""
    base, bst = cell_preds(preds, best["baseline"]), cell_preds(preds, best["best"])
    rows = _rows_of(regions, region_order(regions), 4)
    fig, axes = packed_axes(rows, height=3.4)
    for ax_row, row in zip(axes, rows, strict=True):
        for ax, r in zip(ax_row, row, strict=True):
            _region_panel(
                ax,
                bm,
                r,
                bst[bst.region_id == r.region_id],
                OI["blue"],
                _mae_title(r, base, bst, "best"),
            )
    _suptitle(
        fig,
        f"Best method in every region: {best['best_label']}",
        "Arrows go from the leave-one-site-out prediction to the real site.",
    )
    return _save(fig, out, "2d_correction_all_regions")


def fig_error_map(bm, places, preds, best, out):
    """Empire-wide map of the leave-one-site-out error of the best method."""
    g = cell_preds(preds, best["best"])
    proj, bbox = Laea(40.0, 18.0), (-11, 27, 49, 60)
    fig, ax = plt.subplots(figsize=(13, 7.4))
    new_panel(ax, bm, proj, bbox, 10, 500)
    g = g.sort_values("err_km")
    xy = proj.forward(g.true_lat, g.true_lon)
    sc = ax.scatter(
        *xy.T, c=g.err_km, cmap=ERR_CMAP, vmin=0, vmax=200, s=14, lw=0.2, ec="white", zorder=5
    )
    cb = fig.colorbar(sc, ax=ax, shrink=0.55, pad=0.01, extend="max")
    cb.set_label("leave-one-site-out error (km)")
    ax.set_title(
        f"Where the best method is accurate: {best['best_label']} "
        f"(mean {g.err_km.mean():.0f} km, median {g.err_km.median():.0f} km)",
        loc="left",
        fontsize=12,
        pad=8,
    )
    return _save(fig, out, "2a_error_map")


# ----------------------------------------------------------------------------- figure 2b
def _load_maps(path: Path, centres: dict) -> list[EmpireAffine]:
    folds = json.loads(Path(path).read_text())
    return [EmpireAffine.from_dict({**f, "centres": centres}) for f in folds]


def _nodes(places: pd.DataFrame, rid: str, step: float, dense: float):
    """Ptolemy graticule of a region: lines every ``step``°, sampled every ``dense``°."""
    g = places[places.region_id == rid]
    lon0, lon1 = np.floor(g.Ptolemy_Lon.min()), np.ceil(g.Ptolemy_Lon.max())
    lat0, lat1 = np.floor(g.Ptolemy_Lat.min()), np.ceil(g.Ptolemy_Lat.max())
    lons, lats = np.arange(lon0, lon1 + 1e-9, step), np.arange(lat0, lat1 + 1e-9, step)
    return g, lons, lats, np.arange(lon0, lon1 + 1e-9, dense), np.arange(lat0, lat1 + 1e-9, dense)


def _frame(places_r: pd.DataFrame, rid: str, lon, lat) -> pd.DataFrame:
    """Nodes with the province of the nearest place in Ptolemy's frame."""
    near = cKDTree(places_r[["Ptolemy_Lon", "Ptolemy_Lat"]].to_numpy()).query(np.c_[lon, lat])[1]
    return pd.DataFrame(
        {
            "Ptolemy_Lon": lon,
            "Ptolemy_Lat": lat,
            "region_id": rid,
            "province": places_r.province.to_numpy()[near],
        }
    )


def fig_grid(bm, places, regions, cv_dir, best, sigma, step, out):
    """Ptolemy's graticule warped by the best map, with true-size jackknife ellipses."""
    centres = {r.region_id: (r.lat0, r.lon0) for r in regions.itertuples()}
    maps = _load_maps(Path(cv_dir) / best["best"]["model"] / "maps.json", centres)
    mean = average_models([m.to_dict() for m in maps])
    rows = _rows_of(regions, region_order(regions), 4)
    fig, axes = packed_axes(rows, height=3.4)
    n = len(maps)
    for ax_row, row in zip(axes, rows, strict=True):
        for ax, r in zip(ax_row, row, strict=True):
            proj, bbox = Laea(r.lat0, r.lon0), _panel_bbox(r)
            new_panel(ax, bm, proj, bbox, _step(bbox), _nice_km(bbox, r.lat0), labels=False)
            pr, lons, lats, dlon, dlat = _nodes(places, r.region_id, step, 0.25)
            sites = proj.forward(pr.Modern_Lat, pr.Modern_Lon)
            outline = MultiPoint(sites).convex_hull.buffer(HULL_KM)  # where the data are
            ax.scatter(*sites.T, s=3, c="#777777", alpha=0.5, lw=0, zorder=3)

            def inside(q, outline=outline):
                return shapely.contains_xy(outline, q[:, 0], q[:, 1])

            for fixed, var, col, meridian in (
                (lons, dlat, OI["vermillion"], True),
                (lats, dlon, OI["blue"], False),
            ):
                for v in fixed:
                    lon, lat = (
                        (np.full_like(var, v), var) if meridian else (var, np.full_like(var, v))
                    )
                    p = mean.predict(_frame(pr, r.region_id, lon, lat))
                    q = proj.forward(p[:, 0], p[:, 1])
                    q[~inside(q)] = np.nan
                    ax.plot(q[:, 0], q[:, 1], c=col, lw=0.6, zorder=4)
            gl, gt = np.meshgrid(lons[::2], lats[::2])
            f = _frame(pr, r.region_id, gl.ravel(), gt.ravel())
            pts = np.stack([proj.forward(*np.asarray(m.predict(f)).T) for m in maps])
            for k in range(pts.shape[1]):
                c = pts[:, k, :].mean(axis=0)
                if not inside(c[None, :])[0]:
                    continue
                d = pts[:, k, :] - c
                w, v = np.linalg.eigh((n - 1) / n * d.T @ d)
                ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
                ax.add_patch(
                    Ellipse(
                        c,
                        2 * sigma * np.sqrt(w[1]),
                        2 * sigma * np.sqrt(w[0]),
                        angle=ang,
                        fc="none",
                        ec=INK,
                        lw=0.6,
                        zorder=6,
                    )
                )
            ax.set_title(f"{r.region} (n={r.n_places})", loc="left", fontsize=8, pad=3)
    h = [
        Line2D([], [], c=OI["vermillion"], lw=1, label="Ptolemy's meridians"),
        Line2D([], [], c=OI["blue"], lw=1, label="Ptolemy's parallels"),
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            mfc="none",
            mec=INK,
            ms=6,
            label=f"stability of the map ({sigma:g} jackknife SE, true size)",
        ),
    ]
    _legend_footer(fig, h, 3)
    _suptitle(
        fig,
        f"Ptolemy's grid warped onto the modern map ({best['best_label']})",
        f"Graticule every {step:g}° in Ptolemy's coordinates, drawn where the region has data "
        f"(hull of its sites + {HULL_KM:g} km); one grid per province map.",
    )
    return _save(fig, out, "2b_the_grid")


# ----------------------------------------------------------------------------- figure 3
def fig_results(regions, by_region, tests, summary, preds, best, out):
    """Mean error per region (baseline, one map per region, best) and the error CDF."""
    cells = {
        "baseline": (best["baseline"], "#8c8c8c"),
        "one map per region": ({"model": "region", "post": "none"}, OI["orange"]),
        "best": (best["best"], OI["blue"]),
    }
    order = regions.sort_values("n_places", ascending=False)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [2.2, 1]})
    y = np.arange(len(order))[::-1]
    for k, (name, (c, col)) in enumerate(cells.items()):
        g = by_region[(by_region.model == c["model"]) & (by_region.post == c["post"])]
        g = g.set_index("region_id").loc[order.region_id]
        ax.barh(y + (1 - k) * 0.26, g.mae_km, height=0.25, color=col, label=name)
    t = tests[(tests.model == best["best"]["model"]) & (tests.post == best["best"]["post"])]
    t = t.set_index("scope")
    stars = ["*" if r in t.index and t.loc[r, "significant"] else "" for r in order.region_id]
    ax.set_yticks(
        y,
        [f"{n} (n={k}){s_}" for n, k, s_ in zip(order.region, order.n_places, stars, strict=True)],
    )
    ax.set_xlabel("leave-one-site-out mean error (km)")
    ax.legend(loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title(
        "Error per region (* = best vs baseline significant after Holm, p < 0.05)",
        loc="left",
        fontsize=9,
    )
    for name, (c, col) in cells.items():
        e = np.sort(cell_preds(preds, c).err_km.to_numpy())
        ax2.plot(e, np.arange(1, len(e) + 1) / len(e), c=col, lw=1.6, label=name)
    ax2.set_xlim(0, 400)
    ax2.set_xlabel("error (km)")
    ax2.set_ylabel("share of places within")
    ax2.grid(alpha=0.3)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title("Error distribution (all places)", loc="left", fontsize=9)
    s = summary.set_index(["model", "post"])
    bm, mm = s.loc[tuple(best["baseline"].values())], s.loc[tuple(best["best"].values())]
    fig.suptitle(
        f"How good: mean error {bm.mae_km:.0f} km with one empire map, {mm.mae_km:.0f} km "
        f"with {best['best_label']} ({100 * (1 - mm.mae_km / bm.mae_km):.0f} % less)",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _save(fig, out, "3_how_good")


# ----------------------------------------------------------------------------- figure 4
LEVEL_COLORS = {"alta": OI["green"], "media": OI["sky"], "baja": OI["vermillion"]}


def fig_confidence(bm, regions, preds, best, out):
    """Reliability of the conformal radii, coverage per region and a confidence-level map."""
    g = cell_preds(preds, best["best"])
    fig = plt.figure(figsize=(14, 6.4))
    gs = (
        fig.add_gridspec(2, 2, width_ratios=[1, 1.9], height_ratio=None)
        if False
        else fig.add_gridspec(2, 2, width_ratios=[1, 1.9])
    )
    ax1, ax2, ax3 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1])
    nom = np.linspace(0, 1, 101)
    ax1.plot(nom, nom, c="#999999", ls="--", lw=0.8)
    ax1.plot(nom, [(g.pit <= a).mean() for a in nom], c=OI["blue"], lw=1.6)
    ax1.set_xlabel("nominal coverage")
    ax1.set_ylabel("observed coverage")
    ax1.set_title("Radii are calibrated", loc="left", fontsize=9)
    ax1.spines[["top", "right"]].set_visible(False)
    order = regions.sort_values("n_places", ascending=False)
    x = np.arange(len(order))
    for k, (col, lv) in enumerate((("inside_80", 80), ("inside_90", 90))):
        v = [g[g.region_id == r][col].mean() for r in order.region_id]
        ax2.bar(
            x + (k - 0.5) * 0.38,
            v,
            width=0.36,
            color=[OI["sky"], OI["blue"]][k],
            label=f"{lv} % radius",
        )
        ax2.axhline(lv / 100, c=[OI["sky"], OI["blue"]][k], lw=0.8, ls="--")
    ax2.set_xticks(x, order.region_id, rotation=60, fontsize=6.5)
    ax2.set_ylim(0.5, 1.0)
    ax2.set_ylabel("share inside the radius")
    ax2.legend(loc="lower right", fontsize=6)
    ax2.set_title("Coverage per region", loc="left", fontsize=9)
    ax2.spines[["top", "right"]].set_visible(False)
    proj, bbox = Laea(40.0, 18.0), (-11, 27, 49, 60)
    new_panel(ax3, bm, proj, bbox, 10, 500)
    for lv, col in LEVEL_COLORS.items():
        s = g[g.confidence_level == lv]
        ax3.scatter(
            *proj.forward(s.true_lat, s.true_lon).T,
            s=14,
            c=col,
            lw=0.2,
            ec="white",
            zorder=5,
            label=f"{lv} ({len(s)}): median 90 % radius {s.radius_90.median():.0f} km",
        )
    ax3.legend(loc="upper right", title="confidence level")
    ax3.set_title("Confidence level of each place", loc="left", fontsize=9)
    fig.suptitle(
        f"Per-place confidence: 80 % and 90 % radii cover {g.inside_80.mean():.0%} and "
        f"{g.inside_90.mean():.0%} of the places",
        x=0.01,
        ha="left",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, out, "4_confidence")


# ----------------------------------------------------------------------------- stage
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/empire/data/places.csv")
    parser.add_argument("--regions", default="outputs/empire/data/regions.csv")
    parser.add_argument("--cv-dir", default="outputs/empire/cv")
    parser.add_argument("--reports", default="outputs/empire/reports")
    parser.add_argument("--output-dir", default="outputs/empire/figures")
    args = parser.parse_args(argv)
    params = load_params()
    cfg = params["empire"]
    plt.rcParams.update(STYLE)
    from src.empire.aggregate import load_predictions

    rep, out = Path(args.reports), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    places, regions = pd.read_csv(args.data), pd.read_csv(args.regions)
    raw = pd.read_csv(cfg["dataset"])
    preds = load_predictions(args.cv_dir)
    summary, tests = pd.read_csv(rep / "summary.csv"), pd.read_csv(rep / "paired_tests.csv")
    by_region = pd.read_csv(rep / "by_region.csv")
    best = read_json(rep / "best.json")
    bm = Basemap.from_cache(cfg["geodata"]["cache_dir"])
    fig_cfg = cfg["figures"]
    paths = {
        "data": fig_data(bm, places, raw, regions, out),
        "coverage": fig_coverage(raw, places, out),
        "correction": fig_correction(bm, regions, preds, best, out),
        "all_regions": fig_all_regions(bm, regions, preds, best, out),
        "error_map": fig_error_map(bm, places, preds, best, out),
        "grid": fig_grid(
            bm,
            places,
            regions,
            args.cv_dir,
            best,
            fig_cfg["ellipse_sigma"],
            fig_cfg["grid_step_deg"],
            out,
        ),
        "how_good": fig_results(regions, by_region, tests, summary, preds, best, out),
        "confidence": fig_confidence(bm, regions, preds, best, out),
    }
    for k, p in paths.items():
        print(f"{k}: {p[0]}")


if __name__ == "__main__":
    main()
