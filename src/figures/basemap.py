"""
Basemap and map furniture shared by the figures.

All maps use ETRS89-LAEA Europe (EPSG:3035). Slides look: hillshade from the cached Terrarium
DEM, the Natural Earth 10 m coastline, rivers, a graticule, a scale bar and a north arrow. Paper
look (``src/figures/style.py``): white sea, very light land, thin coastline, light graticule with
degree labels and a small scale bar; no relief, rivers or north arrow. Colours are
colour-blind safe (Okabe-Ito). The cache comes from the ``download_geodata`` stage
(``python3 -m src.site_prior download --cache-dir data/geodata``).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon  # noqa: E402

from src.figures.style import SLIDES_RC, current  # noqa: E402
from src.site_prior import CACHE_DIR, LAND_FILE, SitePriorDataMissing  # noqa: E402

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
PAPER_LAND = "#f2f2f2"

STYLE = SLIDES_RC  # rcParams of the slides look (``src/figures/style.py``)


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

        from src.site_prior import load_dem_mosaic

        land_path = os.path.join(cache_dir, LAND_FILE)
        if not os.path.exists(land_path):
            raise FiguresDataMissing(
                f"{land_path} not found: the figures need the cached basemap. Run "
                "`dvc repro download_geodata` (or `python3 -m src.site_prior download "
                "--cache-dir data/geodata`) first."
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
    st = current()
    if st.paper:
        ext = bm.bounds()
        ax.set_facecolor("white")
        _draw_geom(ax, bm.land, fc=PAPER_LAND, ec="#7a7a7a", lw=0.35, zorder=0.5)
        rivers, north = False, False
        for sp in ax.spines.values():  # a thin neat line around every map
            sp.set_visible(True)
            sp.set_linewidth(0.5)
    else:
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
    st = current()
    lons = np.arange(-10, 6, step)
    lats = np.arange(36, 45, step)
    t = np.linspace(-12, 6, 200)
    line = (
        {"color": "#d0d0d0", "lw": 0.25, "ls": "-"}
        if st.paper
        else {"color": "#8a8a8a", "lw": 0.3, "ls": (0, (2, 2))}
    )
    fs, tc = (st.font_pt, "#333333") if st.paper else (6, "#555555")
    for lon in lons:
        x, y = project(np.full(200, lon), np.linspace(34, 46, 200))
        ax.plot(x, y, zorder=1.5, **line)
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
                    fontsize=fs,
                    color=tc,
                    annotation_clip=False,
                )
    for lat in lats:
        x, y = project(t, np.full(200, lat))
        ax.plot(x, y, zorder=1.5, **line)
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
                    fontsize=fs,
                    color=tc,
                    annotation_clip=False,
                )


def _scalebar(ax, ext, length_km=200):
    st = current()
    if st.paper:  # a plain bar with end ticks and one label
        x0 = ext[0] + 0.05 * (ext[1] - ext[0])
        y0 = ext[2] + 0.05 * (ext[3] - ext[2])
        tick = 0.012 * (ext[3] - ext[2])
        kw = {"color": INK, "lw": 0.6, "solid_capstyle": "butt", "zorder": 5}
        ax.plot([x0, x0 + length_km], [y0, y0], **kw)
        for v in (x0, x0 + length_km / 2, x0 + length_km):
            ax.plot([v, v], [y0, y0 + tick], **kw)
        ax.text(x0 + length_km / 2, y0 + 1.6 * tick, f"{length_km} km", ha="center",
                va="bottom", fontsize=st.font_pt, zorder=5)  # fmt: skip
        return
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


def _save(fig, out_dir, name, formats=None):
    """Slides: tight bounding box, 300 dpi. Paper: the exact figure size (true final size)."""
    st = current()
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for fmt in formats or st.formats:
        p = os.path.join(out_dir, f"{name}.{fmt}")
        if st.paper:  # crop only the white margin: the width stays the column / page width
            fig.savefig(p, dpi=st.dpi, facecolor="white", metadata=_meta(fmt),
                        bbox_inches="tight", pad_inches=0.01)  # fmt: skip
        else:
            fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
        paths.append(p)
    plt.close(fig)
    return paths


def _meta(fmt):
    """No creation date in the PDFs, so the same data give the same file."""
    return {"CreationDate": None} if fmt == "pdf" else {}


def new_figure(name, **kw):
    """A figure of the active style's size for ``name`` (paper: constrained layout)."""
    st = current()
    if st.paper:
        kw.setdefault("layout", "constrained")
    return plt.figure(figsize=st.size(name), **kw)


def legend_below(fig, ax, handles, ncol=3, **slides_kw):
    """Slides: the legend inside ``ax`` (``slides_kw``). Paper: one row below the panels."""
    if current().paper:
        return fig.legend(handles=handles, loc="outside lower center", ncol=ncol)
    return ax.legend(handles=handles, **slides_kw)


def regions_union(regions):
    import shapely

    return shapely.union_all(list(regions.values()))
