"""
Cartographic figures for the paper / slides (``python -m src.figures``).

All maps use ETRS89-LAEA Europe (EPSG:3035) with a hillshade from the cached Terrarium DEM, the
Natural Earth 10 m coastline and rivers, a graticule, a scale bar and a north arrow. Colours are
colour-blind safe (Okabe-Ito for categories, cividis for errors).

Inputs (all local, nothing is downloaded implicitly):

* ``data/external``: land + DEM (``python -m src.site_prior download``) and, optionally, the
  rivers (``python -m src.figures download``, Natural Earth, public domain);
* the expanded dataset (``hispania_expanded`` by default);
* ``--hbayes DIR``: output of ``python -m src.hierarchical`` (province maps, copying errors);
* ``--bench DIR``: one or more folders with ``predictions.csv`` of ``src.experiments`` (searched
  recursively; the split is read from the folder name: ``*random*`` / ``*spatial*``).

By default the four plain-language figures of ``src/figures_clear.py`` are drawn (the problem,
the correction, Ptolemy's grid, how good it is); ``--all`` adds the seven detailed figures below.

Examples::

    python -m src.figures download
    python -m src.figures --bench outs/bench -o figures
    python -m src.figures --all --hbayes outs/hbayes --bench outs/bench -o figures
    python -m src.figures --only study_area distortion
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import urllib.request
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon  # noqa: E402

from .site_prior import CACHE_DIR, LAND_FILE, SitePriorDataMissing  # noqa: E402

MAP_CRS = 3035  # ETRS89-LAEA Europe
EXTENT = (-9.9, 35.75, 4.4, 44.05)  # lon_min, lat_min, lon_max, lat_max
# rough lon/lat outline of the Iberian peninsula + Balearics (cuts France at the Pyrenees and
# North Africa at the Strait), used to clip the province regions and the distortion field
IBERIA_LONLAT = [
    (-10.0, 35.95),
    (-5.0, 35.95),
    (-2.0, 36.6),
    (0.5, 37.5),
    (4.6, 38.5),
    (4.6, 42.43),
    (3.17, 42.43),
    (1.72, 42.5),
    (0.66, 42.84),
    (-0.75, 42.95),
    (-1.45, 43.27),
    (-1.79, 43.39),
    (-1.79, 44.5),
    (-10.0, 44.5),
]
RIVER_FILES = {
    "ne_10m_rivers_lake_centerlines.geojson": "ne_10m_rivers_lake_centerlines.geojson",
    "ne_10m_rivers_europe.geojson": "ne_10m_rivers_europe.geojson",
}
NE_URL = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"

# Okabe-Ito palette
OI = {
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "black": "#000000",
    "grey": "#7f7f7f",
}
PROV_COLORS = {"Baetica": OI["orange"], "Lusitania": OI["sky"], "Tarraconensis": OI["green"]}
PROV_LABEL_AT = {
    "Baetica": (-5.3, 37.75),
    "Lusitania": (-7.6, 39.6),
    "Tarraconensis": (-2.2, 40.85),
}
TYPE_MARKERS = {"city": "o", "river_mouth": "v", "cape": "^", "port": "s"}
TYPE_LABELS = {"city": "city", "river_mouth": "river mouth", "cape": "cape", "port": "port"}
CONF_COLORS = {
    "curated": OI["black"],
    "certain": OI["blue"],
    "probable": OI["orange"],
    "uncertain": OI["purple"],
}
SOURCE_COLORS = {
    "madrid": OI["blue"],
    "greacus": OI["vermillion"],
    "muller": OI["green"],
    "omega": OI["orange"],
    "xi": OI["purple"],
    "given": OI["grey"],
}
SEA, LAND_BASE, INK = "#dce9f2", np.array([0.96, 0.95, 0.92]), "#222222"

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.6,
    "legend.fontsize": 7,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#cccccc",
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "savefig.dpi": 300,
    "figure.dpi": 100,
}


class FiguresDataMissing(SitePriorDataMissing):
    """Raised when the cached basemap data in ``data/external`` is missing."""


# ----------------------------------------------------------------------------- projection
_TF = {}


def _tf(src, dst):
    from pyproj import Transformer

    if (src, dst) not in _TF:
        _TF[src, dst] = Transformer.from_crs(src, dst, always_xy=True)
    return _TF[src, dst]


def project(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """lon/lat degrees -> map km (EPSG:3035)."""
    x, y = _tf(4326, MAP_CRS).transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.asarray(x) / 1000.0, np.asarray(y) / 1000.0


def utm_to_map(xy_km: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """UTM 30N km (the model frame) -> map km."""
    x, y = _tf(25830, MAP_CRS).transform(xy_km[..., 0] * 1000.0, xy_km[..., 1] * 1000.0)
    return np.asarray(x) / 1000.0, np.asarray(y) / 1000.0


def _project_geom(geom):
    import shapely

    return shapely.transform(geom, lambda c: np.column_stack(project(c[:, 0], c[:, 1])))


# ----------------------------------------------------------------------------- basemap
@dataclass
class Basemap:
    """Land polygon, DEM sampler and rivers, all in map km."""

    land: object  # shapely geometry (map km)
    elevation: callable  # (lon, lat) -> metres
    rivers: list = field(default_factory=list)  # [(shapely line in map km, scalerank)]
    res_km: float = 2.0
    _shade: tuple = None

    @classmethod
    def from_cache(cls, cache_dir: str = CACHE_DIR, res_km: float = 2.0) -> Basemap:
        import shapely
        from shapely.geometry import box, shape

        from .site_prior import load_dem_mosaic

        land_path = os.path.join(cache_dir, LAND_FILE)
        if not os.path.exists(land_path):
            raise FiguresDataMissing(
                f"{land_path} not found: the figures need the cached basemap. Run "
                "`python -m src.site_prior download` (and `python -m src.figures download` "
                "for the rivers) first."
            )
        try:
            elev, x0, y0 = load_dem_mosaic(cache_dir)
        except SitePriorDataMissing as e:
            raise FiguresDataMissing(str(e)) from None
        clip = box(EXTENT[0] - 3, EXTENT[1] - 3, EXTENT[2] + 3, EXTENT[3] + 3)
        with open(land_path) as f:
            feats = json.load(f)["features"]
        geoms = [shape(ft["geometry"]).intersection(clip) for ft in feats]
        land = _project_geom(shapely.union_all([g for g in geoms if not g.is_empty]))

        zoom = 9

        def sampler(lon, lat):
            n = 2**zoom * 256
            la = np.radians(np.asarray(lat, float))
            px = (np.asarray(lon, float) + 180) / 360 * n - x0 * 256
            py = (1 - np.log(np.tan(la) + 1 / np.cos(la)) / np.pi) / 2 * n - y0 * 256
            h, w = elev.shape
            ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            out = np.zeros(np.shape(px))
            out[ok] = elev[py[ok].astype(int), px[ok].astype(int)]
            return out

        rivers = []
        for fname in RIVER_FILES:
            path = os.path.join(cache_dir, fname)
            if not os.path.exists(path):
                continue
            with open(path) as f:
                for ft in json.load(f)["features"]:
                    g = shape(ft["geometry"]).intersection(clip)
                    if not g.is_empty:
                        rank = ft["properties"].get("scalerank") or 10
                        rivers.append((_project_geom(g), rank))
        return cls(land, sampler, rivers, res_km)

    @classmethod
    def synthetic(cls, res_km: float = 10.0) -> Basemap:
        """Box-shaped 'Iberia' with a Gaussian mountain, for the tests."""
        from shapely.geometry import LineString, box

        land = _project_geom(box(-9.3, 36.2, 3.2, 43.6))

        def sampler(lon, lat):
            lon, lat = np.asarray(lon, float), np.asarray(lat, float)
            return 200 + 1500 * np.exp(-((lon + 4) ** 2 + (lat - 40.5) ** 2) / 2)

        river = _project_geom(LineString([(-8.5, 41.0), (-5.0, 41.2), (-2.5, 41.8)]))
        return cls(land, sampler, [(river, 3)], res_km)

    def bounds(self):
        lon = np.linspace(EXTENT[0], EXTENT[2], 30)
        lat = np.linspace(EXTENT[1], EXTENT[3], 30)
        lo, la = np.meshgrid(lon, lat)
        x, y = project(lo, la)
        return x.min(), x.max(), y.min(), y.max()

    def shade(self):
        """RGB hillshade image of land (map extent) and its imshow extent."""
        if self._shade is not None:
            return self._shade
        import shapely

        x0, x1, y0, y1 = self.bounds()
        xs = np.arange(x0, x1, self.res_km)
        ys = np.arange(y1, y0, -self.res_km)
        gx, gy = np.meshgrid(xs, ys)
        lon, lat = _tf(MAP_CRS, 4326).transform(gx * 1000, gy * 1000)
        z = np.maximum(self.elevation(lon, lat), 0.0)
        dzdy, dzdx = np.gradient(z, -self.res_km * 1000, self.res_km * 1000)
        exag = 3.0
        slope = np.arctan(exag * np.hypot(dzdx, dzdy))
        aspect = np.arctan2(-dzdx, dzdy)
        az, alt = np.radians(315), np.radians(45)
        hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
        hs = np.clip(hs, 0, 1)
        tint = np.clip(z / 2500.0, 0, 1)[..., None]
        base = LAND_BASE * (1 - 0.25 * tint) + np.array([0.80, 0.76, 0.68]) * 0.25 * tint
        rgb = base * (0.62 + 0.38 * hs[..., None] / max(hs.max(), 1e-9))
        land = shapely.contains_xy(self.land, gx, gy)
        sea = np.array(matplotlib.colors.to_rgb(SEA))
        img = np.where(land[..., None], rgb, sea)
        self._shade = (np.clip(img, 0, 1), (x0, x1, y0, y1))
        return self._shade


def provinces_overlay(places: pd.DataFrame, basemap: Basemap) -> dict:
    """Province regions as dissolved Voronoi cells of the places of each Ptolemaic chapter."""
    import shapely
    from shapely.geometry import MultiPoint

    x, y = project(places.Modern_Lon.to_numpy(), places.Modern_Lat.to_numpy())
    pts = MultiPoint(np.column_stack([x, y]))
    cells = shapely.get_parts(shapely.voronoi_polygons(pts, extend_to=basemap.land.envelope))
    regions = {}
    pt_geoms = shapely.points(np.column_stack([x, y]))
    for cell in cells:
        idx = np.flatnonzero(shapely.contains(cell, pt_geoms))
        if len(idx) == 0:
            continue
        prov = places.province.to_numpy()[idx[0]]
        regions.setdefault(prov, []).append(cell)
    iberia = basemap.land.intersection(_project_geom(shapely.geometry.Polygon(IBERIA_LONLAT)))
    return {p: shapely.union_all(c).intersection(iberia) for p, c in regions.items()}


# ----------------------------------------------------------------------------- map furniture
def draw_basemap(
    ax, bm: Basemap, rivers=True, graticule=True, scalebar=True, north=True, labels=True, shade=True
):
    img, ext = bm.shade()
    ax.set_facecolor(SEA)
    if shade:
        ax.imshow(img, extent=ext, origin="upper", interpolation="bilinear", zorder=0)
    _draw_geom(ax, bm.land, fc="none", ec="#6b6b6b", lw=0.4, zorder=1)
    if rivers:
        for g, rank in bm.rivers:
            lw = max(0.25, 0.9 - 0.08 * rank)
            for line in getattr(g, "geoms", [g]):
                if hasattr(line, "xy"):
                    xs, ys = line.xy
                    ax.plot(xs, ys, color="#6a9ec4", lw=lw, zorder=1.2, solid_capstyle="round")
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if graticule:
        _graticule(ax, ext, labels)
    if scalebar:
        _scalebar(ax, ext)
    if north:
        _north_arrow(ax, ext)


def _draw_geom(ax, geom, **kw):
    for poly in getattr(geom, "geoms", [geom]):
        if poly.geom_type != "Polygon":
            continue
        for ring in [poly.exterior, *poly.interiors]:
            ax.add_patch(Polygon(np.asarray(ring.coords)[:, :2], closed=True, **kw))


def _graticule(ax, ext, labels=True, step=2):
    lons = np.arange(-10, 6, step)
    lats = np.arange(36, 45, step)
    t = np.linspace(-12, 6, 200)
    for lon in lons:
        x, y = project(np.full(200, lon), np.linspace(34, 46, 200))
        ax.plot(x, y, color="#8a8a8a", lw=0.3, ls=(0, (2, 2)), zorder=1.5)
        if labels:
            k = np.argmin(np.abs(y - ext[2]))
            if ext[0] < x[k] < ext[1]:
                ax.annotate(
                    f"{abs(lon)}°{'W' if lon < 0 else 'E' if lon > 0 else ''}",
                    (x[k], ext[2]),
                    xytext=(0, -7),
                    textcoords="offset points",
                    ha="center",
                    va="top",
                    fontsize=6,
                    color="#555555",
                    annotation_clip=False,
                )
    for lat in lats:
        x, y = project(t, np.full(200, lat))
        ax.plot(x, y, color="#8a8a8a", lw=0.3, ls=(0, (2, 2)), zorder=1.5)
        if labels:
            k = np.argmin(np.abs(x - ext[0]))
            if ext[2] < y[k] < ext[3]:
                ax.annotate(
                    f"{lat}°N",
                    (ext[0], y[k]),
                    xytext=(-3, 0),
                    textcoords="offset points",
                    ha="right",
                    va="center",
                    fontsize=6,
                    color="#555555",
                    annotation_clip=False,
                )


def _scalebar(ax, ext, length_km=200):
    x0 = ext[0] + 0.05 * (ext[1] - ext[0])
    y0 = ext[2] + 0.05 * (ext[3] - ext[2])
    h = 0.008 * (ext[3] - ext[2])
    for k in range(4):
        ax.add_patch(
            matplotlib.patches.Rectangle(
                (x0 + k * length_km / 4, y0),
                length_km / 4,
                h,
                fc=INK if k % 2 == 0 else "white",
                ec=INK,
                lw=0.5,
                zorder=5,
            )
        )
    for v in (0, length_km):
        ax.text(x0 + v, y0 + 2.2 * h, f"{int(v)}", ha="center", va="bottom", fontsize=6, zorder=5)
    ax.text(x0 + length_km + 8, y0 + h / 2, "km", ha="left", va="center", fontsize=6, zorder=5)


def _north_arrow(ax, ext):
    x = ext[1] - 0.06 * (ext[1] - ext[0])
    y = ext[3] - 0.16 * (ext[3] - ext[2])
    lon, lat = _tf(MAP_CRS, 4326).transform(x * 1000, y * 1000)
    x2, y2 = project(lon, lat + 0.6)
    d = np.array([x2 - x, y2 - y])
    d = d / np.linalg.norm(d) * 0.07 * (ext[3] - ext[2])
    ax.add_patch(
        FancyArrowPatch(
            (x, y),
            (x + d[0], y + d[1]),
            arrowstyle="-|>,head_width=3,head_length=5",
            color=INK,
            lw=1.0,
            zorder=6,
        )
    )
    ax.text(
        x + d[0] * 1.2,
        y + d[1] * 1.2,
        "N",
        ha="center",
        va="bottom",
        fontsize=8,
        fontweight="bold",
        zorder=6,
    )


def _province_layer(ax, regions, labels=True, lw=0.9):
    for prov, geom in regions.items():
        _draw_geom(
            ax,
            geom,
            fc="none",
            ec=PROV_COLORS.get(prov, OI["grey"]),
            lw=lw,
            ls=(0, (4, 2)),
            zorder=2,
            alpha=0.9,
        )
        if labels:
            lon, lat = PROV_LABEL_AT.get(prov, (None, None))
            if lon is None:
                c = geom.representative_point()
                cx, cy = c.x, c.y
            else:
                cx, cy = project(lon, lat)
            ax.text(
                cx,
                cy,
                prov.upper(),
                ha="center",
                va="center",
                fontsize=7.5,
                color=PROV_COLORS.get(prov, OI["grey"]),
                fontweight="bold",
                alpha=0.85,
                zorder=2.5,
                style="italic",
                path_effects=[matplotlib.patheffects.withStroke(linewidth=2.2, foreground="white")],
            )


def _save(fig, out_dir, name, formats=("png", "pdf")):
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for fmt in formats:
        p = os.path.join(out_dir, f"{name}.{fmt}")
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
        paths.append(p)
    plt.close(fig)
    return paths


def _ellipse_points(mean_utm, cov, scale, n=60):
    vals, vecs = np.linalg.eigh(cov)
    t = np.linspace(0, 2 * np.pi, n)
    circ = np.stack([np.cos(t), np.sin(t)], 1) * np.sqrt(np.maximum(vals, 0)) * scale
    return mean_utm + circ @ vecs.T


# ----------------------------------------------------------------------------- data helpers
def affine_fit(places: pd.DataFrame, by_province=False) -> dict:
    """Least-squares affine map Ptolemy (lon, lat) -> modern UTM km, global or per province."""
    from .site_prior import to_km

    y = to_km(places.Modern_Lat.to_numpy(), places.Modern_Lon.to_numpy())
    x = np.column_stack([places.Ptolemy_Lon, places.Ptolemy_Lat, np.ones(len(places))])
    fits = {"global": np.linalg.lstsq(x, y, rcond=None)[0]}
    if by_province:
        for p, g in places.groupby("province"):
            idx = places.index.get_indexer(g.index)
            fits[p] = np.linalg.lstsq(x[idx], y[idx], rcond=None)[0]
    return fits


def apply_affine(coef, lon, lat):
    return np.column_stack([lon, lat, np.ones(len(np.atleast_1d(lon)))]) @ coef


def hbayes_affines(prov_params: pd.DataFrame) -> dict:
    """Posterior-mean affine maps (as 3x2 lstsq-style coefficients) from province_params.csv."""
    from .hierarchical import PTOL_CENTER

    out = {}
    for prov, g in prov_params.groupby("province"):
        m = g.set_index("param")["mean"]
        a = np.array([[m.A_east_per_lon, m.A_east_per_lat], [m.A_north_per_lon, m.A_north_per_lat]])
        b = np.array([m.b_east_km, m.b_north_km]) - a @ PTOL_CENTER
        out[prov] = np.vstack([a.T, b])
    return out


def province_params_from_fits(fits: dict) -> pd.DataFrame:
    """Inverse of ``hbayes_affines``: lstsq coefficients -> a ``province_params``-like table."""
    from .hierarchical import PTOL_CENTER

    rows = []
    for prov, coef in fits.items():
        a = coef[:2].T
        b = coef[2] + a @ PTOL_CENTER
        vals = {
            "A_east_per_lon": a[0, 0],
            "A_east_per_lat": a[0, 1],
            "A_north_per_lon": a[1, 0],
            "A_north_per_lat": a[1, 1],
            "b_east_km": b[0],
            "b_north_km": b[1],
        }
        rows += [{"province": prov, "param": k, "mean": v} for k, v in vals.items()]
    return pd.DataFrame(rows)


def load_benchmarks(dirs) -> pd.DataFrame:
    """Concatenate ``predictions.csv`` below ``dirs`` (split from the folder name)."""
    frames = []
    for d in dirs or []:
        for f in sorted(glob.glob(os.path.join(d, "**", "predictions.csv"), recursive=True)):
            split = "spatial" if "spatial" in f else "random" if "random" in f else "?"
            p = pd.read_csv(f)
            p["split"] = split
            frames.append(p)
    if not frames:
        return pd.DataFrame()
    p = pd.concat(frames, ignore_index=True)
    return p.drop_duplicates(["split", "dataset", "model", "post", "repeat", "city"])


SHORT = {
    "1st Degree Polynomial": "Linear",
    "Hierarchical Bayes": "HBayes",
    "Hierarchical Bayes (global affine)": "HBayes, global affine",
    "Hierarchical Bayes (no heavy tail)": "HBayes, no heavy tail",
}
DS_SHORT = {
    "muller98": "98",
    "fused_mean98": "98 fused",
    "hispania_expanded": "241",
    "hispania_expanded_certain": "177 certain",
}


def benchmark_table(preds: pd.DataFrame, originals) -> pd.DataFrame:
    """MAE / median / p90 on the original 98 cities (pooled per repeat, mean over repeats),
    paired Wilcoxon vs Linear on muller98, conformal and credible 90 % coverage."""
    from scipy.stats import wilcoxon

    from .uncertainty import conformal_quantile

    p = preds[preds.city.isin(set(originals)) & preds.model.isin(SHORT)].copy()
    rows = []
    for (split, ds, model, post), g in p.groupby(["split", "dataset", "model", "post"]):
        per_rep = g.groupby("repeat").err_km
        row = {
            "split": split,
            "training": DS_SHORT.get(ds, ds),
            "dataset": ds,
            "model": SHORT[model] + (" + prior" if post == "prior" else ""),
            "repeats": g.repeat.nunique(),
            "mae_km": per_rep.mean().mean(),
            "median_km": per_rep.median().mean(),
            "p90_km": per_rep.quantile(0.9).mean(),
        }
        cov = []
        for (rep, fold), t in g.groupby(["repeat", "fold"]):
            cal = g[(g.repeat == rep) & (g.fold != fold)].err_km.to_numpy()
            cov.append((t.err_km <= conformal_quantile(cal, 0.9)).mean())
        row["conformal_cov90"] = float(np.mean(cov))
        if "cr90_km" in g and g.cr90_km.notna().any():
            row["cred_r90_km"] = g.cr90_km.mean()
            row["cred_cov90"] = (g.err_km <= g.cr90_km).mean()
            row["cred_cov80"] = (g.err_km <= g.cr80_km).mean()
        ref = p[
            (p.split == split)
            & (p.dataset == "muller98")
            & (p.model == "1st Degree Polynomial")
            & (p.post == "none")
        ]
        if len(ref) and not (
            ds == "muller98" and model == "1st Degree Polynomial" and post == "none"
        ):
            a = g.groupby("city").err_km.mean()
            b = ref.groupby("city").err_km.mean().reindex(a.index)
            ok = b.notna()
            row["delta_vs_linear98_km"] = float((a[ok] - b[ok]).mean())
            row["wilcoxon_p"] = float(wilcoxon(a[ok], b[ok]).pvalue) if ok.sum() > 5 else np.nan
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["split", "mae_km"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- figures
def fig_study_area(bm, places, out_dir):
    regions = provinces_overlay(places, bm)
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    draw_basemap(ax, bm)
    _province_layer(ax, regions)
    x, y = project(places.Modern_Lon.to_numpy(), places.Modern_Lat.to_numpy())
    for t, mk in TYPE_MARKERS.items():
        for conf, col in CONF_COLORS.items():
            sel = ((places.place_type == t) & (places.confidence == conf)).to_numpy()
            if not sel.any():
                continue
            orig = conf == "curated"
            ax.scatter(
                x[sel],
                y[sel],
                marker=mk,
                s=26 if orig else 16,
                fc=col if not orig else "white",
                ec=col if not orig else INK,
                lw=1.1 if orig else 0.4,
                zorder=4 if orig else 3,
                alpha=0.95,
            )
    type_h = [
        Line2D([], [], ls="", marker=m, mfc="#bbbbbb", mec=INK, mew=0.5, ms=5, label=TYPE_LABELS[t])
        for t, m in TYPE_MARKERS.items()
        if (places.place_type == t).any()
    ]
    conf_h = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            mfc="white",
            mec=INK,
            mew=1.1,
            ms=5.5,
            label=f"original 98 ({(places.confidence == 'curated').sum()})",
        )
    ]
    conf_h += [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            mfc=c,
            mec=c,
            ms=5,
            label=f"new, {k} ({(places.confidence == k).sum()})",
        )
        for k, c in CONF_COLORS.items()
        if k != "curated" and (places.confidence == k).any()
    ]
    leg1 = ax.legend(
        handles=type_h,
        title="place type",
        loc="lower right",
        bbox_to_anchor=(0.995, 0.005),
        title_fontsize=7,
    )
    ax.add_artist(leg1)
    ax.legend(
        handles=conf_h,
        title="identification",
        loc="lower right",
        bbox_to_anchor=(0.995, 0.25),
        title_fontsize=7,
    )
    ax.set_title(f"Ptolemy's Hispania: {len(places)} identified places (Geography II.4-6)")
    ax.text(
        0.005,
        -0.045,
        "Province outlines: Voronoi regions of the places listed in each "
        "Ptolemaic chapter (approximate). Basemap: Natural Earth, Terrarium DEM. "
        "ETRS89-LAEA.",
        transform=ax.transAxes,
        fontsize=5.5,
        color="#555555",
        va="top",
    )
    return _save(fig, out_dir, "01_study_area")


def fig_displacement(bm, places, out_dir):
    fits = affine_fit(places)
    pred = apply_affine(
        fits["global"], places.Ptolemy_Lon.to_numpy(), places.Ptolemy_Lat.to_numpy()
    )
    from .site_prior import to_km

    true = to_km(places.Modern_Lat.to_numpy(), places.Modern_Lon.to_numpy())
    err = np.linalg.norm(pred - true, axis=1)
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(10.5, 4.6), gridspec_kw={"width_ratios": [1, 1.18], "wspace": 0.08}
    )
    # (a) Ptolemy's own frame
    for prov, col in PROV_COLORS.items():
        s = (places.province == prov).to_numpy()
        a1.scatter(
            places.Ptolemy_Lon[s],
            places.Ptolemy_Lat[s],
            s=10,
            c=col,
            ec="white",
            lw=0.3,
            label=prov,
            zorder=3,
        )
    a1.set_aspect(1 / np.cos(np.radians(40)))
    a1.set_xlabel("Ptolemaic longitude (° east of the Fortunate Isles)")
    a1.set_ylabel("Ptolemaic latitude (°N)")
    a1.grid(color="#bbbbbb", lw=0.4, ls=(0, (2, 2)))
    a1.set_facecolor("#fbfaf7")
    a1.legend(loc="lower right")
    a1.set_title("(a) Ptolemy's coordinates as transmitted")
    # (b) modern map with displacement vectors
    draw_basemap(a2, bm, labels=True)
    px, py = utm_to_map(pred)
    tx, ty = project(places.Modern_Lon.to_numpy(), places.Modern_Lat.to_numpy())
    norm = Normalize(0, np.quantile(err, 0.95))
    cmap = plt.get_cmap("cividis")
    for i in np.argsort(err):
        a2.annotate(
            "",
            xy=(tx[i], ty[i]),
            xytext=(px[i], py[i]),
            arrowprops={
                "arrowstyle": "-|>,head_width=0.22,head_length=0.45",
                "color": cmap(norm(err[i])),
                "lw": 0.5 + 0.9 * norm(err[i]),
                "shrinkA": 0,
                "shrinkB": 1.5,
                "alpha": 0.9,
            },
            zorder=3,
        )
    a2.scatter(px, py, s=4, fc="white", ec=INK, lw=0.3, zorder=4)
    a2.scatter(tx, ty, s=5, c=INK, zorder=4, lw=0)
    a2.legend(
        handles=[
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=4,
                mfc="white",
                mec=INK,
                mew=0.6,
                label="Ptolemy, global affine map",
            ),
            Line2D(
                [], [], ls="", marker="o", ms=4, mfc=INK, mec=INK, label="identified modern site"
            ),
        ],
        loc="lower right",
        fontsize=7,
        framealpha=0.9,
    )
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=a2, fraction=0.035, pad=0.01, extend="max")
    cb.set_label("displacement (km)")
    a2.set_title(f"(b) affine-mapped Ptolemy position → true site (mean {err.mean():.0f} km)")
    return _save(fig, out_dir, "02_ptolemy_vs_modern")


def fig_distortion(bm, places, out_dir, prov_params=None):
    import shapely
    from scipy.interpolate import RBFInterpolator

    from .site_prior import to_km

    regions = provinces_overlay(places, bm)
    affines = (
        hbayes_affines(prov_params)
        if prov_params is not None
        else affine_fit(places, by_province=True)
    )
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4.4), gridspec_kw={"wspace": 0.04})
    draw_basemap(a1, bm, rivers=False, graticule=False)
    lon_g, lat_g = np.arange(3, 22, 1.0), np.arange(35, 46, 0.5)
    for prov, coef in affines.items():
        if prov not in regions:
            continue
        reg = regions[prov]
        col = PROV_COLORS.get(prov, OI["grey"])
        lines = [(np.full(80, lo), np.linspace(34, 46, 80)) for lo in lon_g]
        lines += [(np.linspace(2, 23, 120), np.full(120, la)) for la in lat_g]
        for lo, la in lines:
            xy = apply_affine(coef, lo, la)
            mx, my = utm_to_map(xy)
            inside = shapely.contains_xy(reg, mx, my)
            mx, my = np.where(inside, mx, np.nan), np.where(inside, my, np.nan)
            major = (lo[0] == lo[-1] and lo[0] % 2 == 0) or (la[0] == la[-1] and la[0] % 1 == 0)
            a1.plot(mx, my, color=col, lw=0.8 if major else 0.35, zorder=3)
    _province_layer(a1, regions, labels=True, lw=0.6)
    _graticule(a1, bm.bounds(), labels=True)
    a1.set_title("(a) Ptolemy's 1° × 0.5° grid warped per province")
    # (b) residual displacement field after the global affine map
    fits = affine_fit(places)
    pred = apply_affine(
        fits["global"], places.Ptolemy_Lon.to_numpy(), places.Ptolemy_Lat.to_numpy()
    )
    true = to_km(places.Modern_Lat.to_numpy(), places.Modern_Lon.to_numpy())
    resid = true - pred
    rbf = RBFInterpolator(true, resid, kernel="thin_plate_spline", smoothing=len(true) * 25.0)
    x0, x1, y0, y1 = bm.bounds()
    gx, gy = np.meshgrid(np.linspace(x0, x1, 320), np.linspace(y0, y1, 240))
    lon, lat = _tf(MAP_CRS, 4326).transform(gx * 1000, gy * 1000)
    from .site_prior import to_km as tk

    utm = tk(lat.ravel(), lon.ravel())
    field_ = rbf(utm)
    mag = np.linalg.norm(field_, axis=1).reshape(gx.shape)
    land = shapely.contains_xy(regions_union(regions), gx, gy)
    draw_basemap(a2, bm, rivers=False)
    im = a2.pcolormesh(
        gx,
        gy,
        np.where(land, mag, np.nan),
        cmap="cividis",
        shading="auto",
        alpha=0.75,
        zorder=1.6,
        vmin=0,
        vmax=np.nanquantile(mag[land], 0.98),
    )
    step = 16
    q = field_.reshape(gx.shape + (2,))
    sl = (slice(None, None, step), slice(None, None, step))
    keep = land[sl]
    a2.quiver(
        gx[sl][keep],
        gy[sl][keep],
        q[..., 0][sl][keep],
        q[..., 1][sl][keep],
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.0025,
        color="white",
        edgecolor=INK,
        linewidth=0.3,
        zorder=3,
    )
    cb = fig.colorbar(im, ax=a2, fraction=0.035, pad=0.01)
    cb.set_label("smoothed residual displacement (km)")
    a2.set_title("(b) residual distortion after a global affine map")
    return _save(fig, out_dir, "03_distortion_field")


def regions_union(regions):
    import shapely

    return shapely.union_all(list(regions.values()))


def fig_uncertainty(bm, preds, out_dir, dataset="hispania_expanded", model="Hierarchical Bayes"):
    from .site_prior import to_km

    p = preds[
        (preds.dataset == dataset)
        & (preds.model == model)
        & (preds.post == "none")
        & (preds.split == "random")
    ]
    if p.empty or "sxx" not in p:
        return []
    p = p[p.repeat == p.repeat.min()]
    from scipy.stats import chi2

    scale = np.sqrt(chi2.ppf(0.9, 2))
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    draw_basemap(ax, bm)
    mean = to_km(p.pred_lat.to_numpy(), p.pred_lon.to_numpy())
    true = to_km(p.true_lat.to_numpy(), p.true_lon.to_numpy())
    covs = np.stack(
        [
            np.array([[p.sxx.iloc[i], p.sxy.iloc[i]], [p.sxy.iloc[i], p.syy.iloc[i]]])
            for i in range(len(p))
        ]
    )
    resid = true - mean
    d2 = np.einsum("ni,nij,nj->n", resid, np.linalg.inv(covs), resid)
    inside = d2 <= scale**2
    # drawing all ~240 ellipses hides the map: show every miss plus a spatially thinned subset
    # of covering ellipses (greedy farthest-point sampling on the posterior means)
    show = ~inside
    n_cover = min(18, int(inside.sum()))
    cand = np.flatnonzero(inside)
    if n_cover:
        chosen = [cand[np.argmin(np.linalg.norm(mean[cand] - mean.mean(0), axis=1))]]
        dmin = np.linalg.norm(mean[cand] - mean[chosen[0]], axis=1)
        while len(chosen) < n_cover:
            k = int(np.argmax(dmin))
            chosen.append(cand[k])
            dmin = np.minimum(dmin, np.linalg.norm(mean[cand] - mean[cand[k]], axis=1))
        show[chosen] = True
    for i in np.flatnonzero(show):
        mx, my = utm_to_map(_ellipse_points(mean[i], covs[i], scale))
        col = OI["blue"] if inside[i] else OI["vermillion"]
        ax.fill(mx, my, fc=col, alpha=0.10, ec="none", zorder=2)
        ax.plot(mx, my, color=col, lw=0.7, alpha=0.9, zorder=2.1)
    pmx, pmy = utm_to_map(mean)
    tmx, tmy = utm_to_map(true)
    for i in range(len(p)):
        ax.plot([pmx[i], tmx[i]], [pmy[i], tmy[i]], color="#555555", lw=0.35, zorder=3)
    ax.scatter(pmx, pmy, s=6, c=OI["blue"], zorder=4, lw=0, label="posterior mean (held out)")
    ax.scatter(tmx, tmy, s=10, marker="*", c=INK, zorder=5, lw=0, label="true site")
    cov = inside.mean()
    handles = [
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            ms=4,
            mfc=OI["blue"],
            mec="none",
            label="posterior mean (held-out fold)",
        ),
        Line2D([], [], ls="", marker="*", ms=6, mfc=INK, mec="none", label="true site"),
        matplotlib.patches.Patch(
            fc=OI["blue"], alpha=0.3, ec=OI["blue"], label="90 % credible ellipse, covers (subset)"
        ),
        matplotlib.patches.Patch(
            fc=OI["vermillion"],
            alpha=0.3,
            ec=OI["vermillion"],
            label="90 % credible ellipse, misses (all)",
        ),
    ]
    ax.legend(handles=handles, loc="lower right")
    ax.set_title(
        f"Hierarchical Bayes: held-out 90 % credible ellipses ({len(p)} places)\n"
        f"random 5-fold CV, repeat 1 — empirical coverage {100 * cov:.0f} %",
        fontsize=10,
    )
    return _save(fig, out_dir, "04_posterior_uncertainty")


def fig_copy_errors(
    bm,
    places,
    copy,
    prov_params,
    out_dir,
    n_places=10,
    highlight=("Turmogum", "GRACURRIS", "VALERIA", "REGINA"),
):
    from .site_prior import to_km

    affines = hbayes_affines(prov_params)
    best = copy.groupby("city").p_copy_error.max().sort_values(ascending=False)
    chosen = [c for c in highlight if c in best.index]
    for c in best.index:
        if len(chosen) >= n_places:
            break
        if c not in chosen:
            chosen.append(c)
    fig = plt.figure(figsize=(11, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.22)
    ax = fig.add_subplot(gs[0])
    draw_basemap(ax, bm, rivers=False)
    pl = places.set_index("City")
    for c in chosen:
        g = copy[copy.city == c]
        coef = affines.get(g.province.iloc[0], affines["global"])
        xy = apply_affine(coef, g.ptolemy_lon.to_numpy(), g.ptolemy_lat.to_numpy())
        mx, my = utm_to_map(xy)
        t = to_km([pl.loc[c, "Modern_Lat"]], [pl.loc[c, "Modern_Lon"]])
        tx, ty = utm_to_map(t)
        for k in range(len(g)):
            ax.plot([mx[k], tx[0]], [my[k], ty[0]], color="#777777", lw=0.5, zorder=3)
        for k, (_, o) in enumerate(g.iterrows()):
            big = o.p_copy_error > 0.5
            ax.scatter(
                mx[k],
                my[k],
                s=34 if big else 18,
                c=SOURCE_COLORS[o.source],
                marker="X" if big else "o",
                ec="white",
                lw=0.4,
                zorder=5,
            )
        ax.scatter(tx, ty, s=40, marker="*", c=INK, zorder=6, lw=0)
        ax.annotate(
            c.title(),
            (tx[0], ty[0]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=6.5,
            zorder=7,
            path_effects=[matplotlib.patheffects.withStroke(linewidth=2, foreground="white")],
        )
    srcs = [s for s in SOURCE_COLORS if s in set(copy.source)]
    handles = [
        Line2D([], [], ls="", marker="o", ms=5, mfc=SOURCE_COLORS[s], mec="white", label=s)
        for s in srcs
    ]
    handles += [
        Line2D(
            [], [], ls="", marker="X", ms=6, mfc="#999999", mec="white", label="P(copy error) > 0.5"
        ),
        Line2D([], [], ls="", marker="*", ms=7, mfc=INK, mec="none", label="true site"),
    ]
    ax.legend(handles=handles, loc="lower right", title="observation (mapped)", title_fontsize=7)
    ax.set_title("(a) observations of each source, mapped by the province affine")
    ax2 = fig.add_subplot(gs[1])
    gap = copy_error_gaps(copy)
    for src in srcs:
        g = gap[gap.source == src]
        ax2.scatter(
            g.gap_arcmin / 60,
            g.p_copy_error,
            s=14,
            c=SOURCE_COLORS[src],
            ec="white",
            lw=0.3,
            label=src,
            alpha=0.9,
            zorder=3,
        )
    notable = gap[(gap.p_copy_error > 0.5)].sort_values("gap_arcmin", ascending=False)
    lab = pd.concat([gap[gap.city.isin(highlight) & (gap.p_copy_error > 0.5)], notable.head(6)])
    # labels in a column right of the point cloud, with leader lines (no overlaps)
    lab = lab.drop_duplicates(["city", "source"]).sort_values("p_copy_error", ascending=False)
    x_text = max(3.2, gap.gap_arcmin.max() / 60 * 1.25)
    for k, (_, r) in enumerate(lab.iterrows()):
        name = r.city.title()
        name = name if len(name) <= 20 else name[:19] + "…"
        ax2.annotate(
            f"{name} [{r.source}]",
            (r.gap_arcmin / 60, r.p_copy_error),
            xytext=(x_text, 0.95 - 0.065 * k),
            textcoords="data",
            fontsize=5.8,
            ha="left",
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": "#777777",
                "lw": 0.4,
                "shrinkA": 1,
                "shrinkB": 2,
            },
            path_effects=[matplotlib.patheffects.withStroke(linewidth=1.8, foreground="white")],
            zorder=4,
        )
    ax2.set_xscale("symlog", linthresh=0.25)
    ax2.set_xlim(-0.02, x_text * 5.5)
    ax2.set_ylim(-0.04, 1.06)
    ax2.axhline(0.5, color="#999999", lw=0.6, ls=(0, (3, 2)))
    ax2.set_xlabel("distance to the other sources of the same place (°, symlog)")
    ax2.set_ylabel("posterior probability of a copying error")
    ax2.grid(color="#eeeeee", lw=0.5)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.legend(loc="center left", fontsize=6.5, title="source", title_fontsize=7)
    n_hi = int((copy.p_copy_error > 0.5).sum())
    ax2.set_title(f"(b) {n_hi} of {len(copy)} observations flagged (P > 0.5)")
    return _save(fig, out_dir, "05_copying_errors")


def copy_error_gaps(copy: pd.DataFrame) -> pd.DataFrame:
    """Distance (arcmin) of each observation to the median of the other sources of its place."""
    rows = []
    key = "place_id" if "place_id" in copy else "city"
    copy = copy.sort_values(key, kind="stable")
    for _, g in copy.groupby(key, sort=False):
        xy = g[["ptolemy_lon", "ptolemy_lat"]].to_numpy()
        for k in range(len(g)):
            others = np.delete(xy, k, axis=0)
            d = np.nan if len(others) == 0 else np.hypot(*(xy[k] - np.median(others, 0)))
            rows.append(d * 60)
    return copy.assign(gap_arcmin=rows)


def fig_model_comparison(table, preds, originals, out_dir):
    if table.empty:
        return []
    from scipy.stats import chi2

    from .uncertainty import conformal_quantile

    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(10.5, 4.4), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.45}
    )
    t = table.copy()
    t["label"] = t.model + "  [" + t.training + "]"
    order = t[t.split == "random"].sort_values("mae_km", ascending=False).label.tolist()
    order += [lab for lab in t.label.unique() if lab not in order]
    ypos = {lab: k for k, lab in enumerate(order)}
    for split, col, off in (("random", OI["blue"], -0.15), ("spatial", OI["vermillion"], 0.15)):
        g = t[t.split == split]
        y = np.array([ypos[lab] for lab in g.label]) + off
        a1.hlines(y, g.mae_km, g.p90_km, color=col, lw=0.6, alpha=0.6)
        a1.scatter(g.mae_km, y, c=col, s=22, zorder=3, label=f"{split} CV: MAE")
        a1.scatter(g.p90_km, y, fc="white", ec=col, s=22, zorder=3, label=f"{split} CV: p90")
    a1.set_yticks(range(len(order)), order, fontsize=6.5)
    a1.set_xlabel("km (filled: MAE, open: 90th percentile)")
    a1.grid(axis="x", color="#dddddd", lw=0.5)
    a1.spines[["top", "right"]].set_visible(False)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=4, fontsize=6.5)
    a1.set_title("(a) held-out error on the original 98 cities  [training set in brackets]")
    # (b) calibration: nominal vs empirical coverage
    levels = np.linspace(0.5, 0.95, 10)
    p = preds[preds.city.isin(set(originals)) & (preds.post == "none")]
    styles = {"random": "-", "spatial": "--"}
    for split in ("random", "spatial"):
        for model, ds, col, kind in (
            ("Hierarchical Bayes", "hispania_expanded", OI["green"], "credible"),
            ("Hierarchical Bayes", "muller98", OI["blue"], "credible"),
            ("Hierarchical Bayes", "hispania_expanded", OI["orange"], "conformal"),
            ("1st Degree Polynomial", "muller98", OI["grey"], "conformal"),
        ):
            g = p[(p.split == split) & (p.model == model) & (p.dataset == ds)]
            if g.empty or (kind == "credible" and ("sxx" not in g or g.sxx.isna().all())):
                continue
            cov = []
            for lv in levels:
                if kind == "credible":
                    from .site_prior import to_km

                    m = to_km(g.pred_lat.to_numpy(), g.pred_lon.to_numpy())
                    tr = to_km(g.true_lat.to_numpy(), g.true_lon.to_numpy())
                    r = tr - m
                    det = g.sxx.to_numpy() * g.syy.to_numpy() - g.sxy.to_numpy() ** 2
                    d2 = (
                        g.syy.to_numpy() * r[:, 0] ** 2
                        - 2 * g.sxy.to_numpy() * r[:, 0] * r[:, 1]
                        + g.sxx.to_numpy() * r[:, 1] ** 2
                    ) / det
                    cov.append((d2 <= chi2.ppf(lv, 2)).mean())
                else:
                    c = []
                    for (rep, fold), tt in g.groupby(["repeat", "fold"]):
                        cal = g[(g.repeat == rep) & (g.fold != fold)].err_km.to_numpy()
                        c.append((tt.err_km <= conformal_quantile(cal, lv)).mean())
                    cov.append(np.mean(c))
            name = f"{SHORT[model]} {kind} [{DS_SHORT[ds]}], {split}"
            a2.plot(
                levels,
                cov,
                styles[split],
                color=col,
                lw=1.2,
                marker="o",
                ms=2.5,
                label=name,
            )
    a2.plot([0.5, 0.95], [0.5, 0.95], color="#999999", lw=0.6, ls=":", label="ideal")
    a2.set_xlabel("nominal coverage")
    a2.set_ylabel("empirical coverage (original 98)")
    a2.set_aspect("equal")
    seen, handles = set(), []
    for ln in a2.get_lines():
        lab = ln.get_label()
        if lab.startswith("_") or lab == "ideal":
            continue
        key = lab.rsplit(",", 1)[0]
        if key not in seen:
            seen.add(key)
            handles.append(
                Line2D([], [], color=ln.get_color(), marker="o", ms=2.5, lw=1.2, label=key)
            )
    handles += [
        Line2D([], [], color=INK, lw=1.0, ls="-", label="random CV"),
        Line2D([], [], color=INK, lw=1.0, ls="--", label="spatial CV"),
        Line2D([], [], color="#999999", lw=0.8, ls=":", label="ideal"),
    ]
    a2.legend(
        handles=handles,
        fontsize=6,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncol=2,
        frameon=False,
    )
    a2.grid(color="#eeeeee", lw=0.5)
    a2.set_title("(b) calibration of the 50-95 % regions")
    return _save(fig, out_dir, "06_model_comparison")


def fig_error_maps(bm, preds, originals, out_dir):
    panels = [
        ("muller98", "1st Degree Polynomial", "none", "Linear [98]"),
        ("muller98", "1st Degree Polynomial", "prior", "Linear + prior [98]"),
        ("muller98", "Hierarchical Bayes", "none", "HBayes [98]"),
        ("hispania_expanded", "1st Degree Polynomial", "prior", "Linear + prior [241]"),
        ("hispania_expanded", "Hierarchical Bayes", "none", "HBayes [241]"),
        ("hispania_expanded", "Hierarchical Bayes", "prior", "HBayes + prior [241]"),
    ]
    p = preds[preds.city.isin(set(originals)) & (preds.split == "random")]
    data = []
    for ds, m, post, lab in panels:
        g = p[(p.dataset == ds) & (p.model == m) & (p.post == post)]
        if not g.empty:
            data.append(
                (
                    lab,
                    g.groupby("city").agg(
                        err=("err_km", "mean"), lat=("true_lat", "first"), lon=("true_lon", "first")
                    ),
                )
            )
    if not data:
        return []
    vmax = max(np.quantile(d.err, 0.95) for _, d in data)
    ncol = min(3, len(data))
    nrow = int(np.ceil(len(data) / ncol))
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(3.3 * ncol, 2.75 * nrow), gridspec_kw={"wspace": 0.03, "hspace": 0.12}
    )
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(data) :]:
        ax.set_visible(False)
    for k, (ax, (lab, d)) in enumerate(zip(axes, data, strict=False)):
        draw_basemap(ax, bm, rivers=False, labels=False, scalebar=k == 0, north=k == ncol - 1)
        x, y = project(d.lon.to_numpy(), d.lat.to_numpy())
        sc = ax.scatter(
            x, y, c=d.err, cmap="cividis", vmin=0, vmax=vmax, s=12, ec=INK, lw=0.3, zorder=4
        )
        ax.set_title(f"{lab}: MAE {d.err.mean():.0f} km", fontsize=8)
    cb = fig.colorbar(sc, ax=axes[: len(data)].tolist(), fraction=0.015, pad=0.01, extend="max")
    cb.set_label("held-out error (km), mean of repeats")
    return _save(fig, out_dir, "07_error_small_multiples")


# ----------------------------------------------------------------------------- driver
FIGURES = (
    "study_area",
    "displacement",
    "distortion",
    "uncertainty",
    "copy_errors",
    "model_comparison",
    "error_maps",
)


CLEAR_FIGURES = ("problem", "correction", "grid", "how_good")  # src/figures_clear.py


def make_figures(bm, places, out_dir, prov_params=None, copy=None, preds=None, only=None):
    """Draw every figure whose inputs are available; returns ``{name: [paths]}``."""
    plt.rcParams.update(STYLE)
    import matplotlib.patheffects  # noqa: F401

    preds = preds if preds is not None else pd.DataFrame()
    originals = (
        places.loc[places.is_original98.astype(bool), "City"].tolist()
        if ("is_original98" in places)
        else places.City.tolist()
    )
    table = benchmark_table(preds, originals) if not preds.empty else pd.DataFrame()
    out = {}
    todo = only or FIGURES
    if "study_area" in todo:
        out["study_area"] = fig_study_area(bm, places, out_dir)
    if "displacement" in todo:
        out["displacement"] = fig_displacement(bm, places, out_dir)
    if "distortion" in todo:
        out["distortion"] = fig_distortion(bm, places, out_dir, prov_params)
    if "uncertainty" in todo and not preds.empty:
        out["uncertainty"] = fig_uncertainty(bm, preds, out_dir)
    if "copy_errors" in todo and copy is not None and prov_params is not None:
        out["copy_errors"] = fig_copy_errors(bm, places, copy, prov_params, out_dir)
    if "model_comparison" in todo and not table.empty:
        out["model_comparison"] = fig_model_comparison(table, preds, originals, out_dir)
        table.to_csv(os.path.join(out_dir, "benchmark_table.csv"), index=False)
    if "error_maps" in todo and not preds.empty:
        out["error_maps"] = fig_error_maps(bm, preds, originals, out_dir)
    return {k: v for k, v in out.items() if v}


def download(cache_dir: str = CACHE_DIR) -> None:
    """Fetch the Natural Earth 10 m rivers (public domain) into the cache."""
    os.makedirs(cache_dir, exist_ok=True)
    for fname in RIVER_FILES:
        path = os.path.join(cache_dir, fname)
        if not os.path.exists(path):
            print(f"downloading {fname}")
            urllib.request.urlretrieve(NE_URL + fname, path + ".part")
            os.replace(path + ".part", path)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("command", nargs="?", default="draw", choices=["draw", "download"])
    parser.add_argument("-d", "--dataset", default="hispania_expanded")
    parser.add_argument("--hbayes", help="output folder of `python -m src.hierarchical`")
    parser.add_argument("--bench", nargs="*", default=[], help="folders with predictions.csv")
    parser.add_argument("--cache", default=CACHE_DIR)
    parser.add_argument(
        "--only", nargs="+", choices=CLEAR_FIGURES + FIGURES, help="draw only these figures"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="also draw the 7 detailed figures (study area, distortion field, HBayes, ...)",
    )
    parser.add_argument("-o", "--output", default="figures")
    args = parser.parse_args(argv)
    if args.command == "download":
        download(args.cache)
        return
    from .config import DATASETS, DataConfig
    from .data_loader import DataLoader

    try:
        bm = Basemap.from_cache(args.cache)
    except FiguresDataMissing as e:
        raise SystemExit(f"error: {e}") from None
    if not bm.rivers:
        print("note: no rivers in the cache (`python -m src.figures download` to add them)")
    places = DataLoader(DataConfig()).load_data(DATASETS.get(args.dataset, args.dataset))
    places = places.reset_index(drop=True)
    prov = copy = None
    if args.hbayes:
        prov = pd.read_csv(os.path.join(args.hbayes, "province_params.csv"))
        copy = pd.read_csv(os.path.join(args.hbayes, "copy_errors.csv"))
    preds = load_benchmarks(args.bench)
    from .figures_clear import make_clear_figures

    clear = [f for f in (args.only or CLEAR_FIGURES) if f in CLEAR_FIGURES]
    out = make_clear_figures(bm, places, preds, args.output, clear) if clear else {}
    detailed = [f for f in (args.only or (FIGURES if args.all else ())) if f in FIGURES]
    if detailed:
        out.update(make_figures(bm, places, args.output, prov, copy, preds, detailed))
    for name, paths in out.items():
        print(f"{name:<18} " + "  ".join(paths))


if __name__ == "__main__":
    main()
