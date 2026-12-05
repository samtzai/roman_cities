"""
Geographic post-processing of predicted city locations.

Two corrections, both applied *after* the coordinate model (no new model inputs):

* ``coast``: predictions that fall in the sea are moved to the nearest point at least
  ``inland_km`` (default 5 km) inside the coastline.
* ``prior``: land / terrain prior. Each prediction is replaced by the posterior mean of

      N(site | prediction, sigma)  x  1[site on land]  x  (p_city(terrain) / p_land(terrain))^lam

  over a grid of candidate sites around it. ``sigma`` comes from the training residuals,
  ``p_city`` is a KDE of (elevation, slope) at the training cities and ``p_land`` the same at
  random land points; Roman cities sit on clearly lower and flatter ground than average.
  ``lam=0`` keeps only the land constraint.

External data (not in git) is cached in ``data/external/``::

    python -m src.site_prior download      # Natural Earth 10m land + Terrarium DEM tiles
    python -m src.site_prior status

Everything that needs the data raises ``SitePriorDataMissing`` with instructions when the
cache is empty; nothing is downloaded implicitly.
"""

import argparse
import glob
import math
import os
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

CACHE_DIR = os.path.join("data", "geodata")
LAND_FILE = "ne_10m_land.geojson"
LAND_URL = (
    "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
    "ne_10m_land.geojson"
)
TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
DEM_ZOOM = 9  # ~230 m pixels over Iberia; 374 tiles, ~50 MB
# lon_min, lat_min, lon_max, lat_max
DEM_BBOX = (-10.0, 35.8, 4.5, 44.2)
# area used to sample "random land" (Iberia, excluding the French side of the Pyrenees)
LAND_SAMPLE_BBOX = (-9.5, 36.0, 3.3, 43.8)
UTM_CRS = 25830  # ETRS89 / UTM 30N, used in km


class SitePriorDataMissing(RuntimeError):  # noqa: N818 (public name)
    """Raised when the land mask / DEM cache is not available."""


# ----------------------------------------------------------------------------- projection
def _transformers():
    from pyproj import Transformer

    return (
        Transformer.from_crs(4326, UTM_CRS, always_xy=True),
        Transformer.from_crs(UTM_CRS, 4326, always_xy=True),
    )


_FWD, _INV = None, None


def to_km(lat, lon) -> np.ndarray:
    """(lat, lon) degrees -> (n, 2) ETRS89/UTM30N coordinates in km."""
    global _FWD, _INV
    if _FWD is None:
        _FWD, _INV = _transformers()
    x, y = _FWD.transform(np.asarray(lon, float), np.asarray(lat, float))
    return np.column_stack([x, y]) / 1000.0


def from_km(xy) -> tuple[np.ndarray, np.ndarray]:
    """(n, 2) UTM km -> (lat, lon) degrees."""
    global _FWD, _INV
    if _INV is None:
        _FWD, _INV = _transformers()
    lon, lat = _INV.transform(xy[:, 0] * 1000.0, xy[:, 1] * 1000.0)
    return np.asarray(lat), np.asarray(lon)


# ----------------------------------------------------------------------------- download
def _tile_range(bbox=DEM_BBOX, zoom=DEM_ZOOM):
    def tx(lon):
        return int((lon + 180) / 360 * 2**zoom)

    def ty(lat):
        r = math.radians(lat)
        return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2**zoom)

    lon0, lat0, lon1, lat1 = bbox
    return range(tx(lon0), tx(lon1) + 1), range(ty(lat1), ty(lat0) + 1)


def _fetch(url: str, dest: str) -> None:
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        f.write(r.read())
    os.replace(tmp, dest)


def download(cache_dir: str = CACHE_DIR, zoom: int = DEM_ZOOM, bbox=DEM_BBOX, workers: int = 16):
    """Download the land mask and DEM tiles into ``cache_dir`` (existing files are kept)."""
    tile_dir = os.path.join(cache_dir, f"terrarium_z{zoom}")
    os.makedirs(tile_dir, exist_ok=True)
    jobs = []
    land = os.path.join(cache_dir, LAND_FILE)
    if not os.path.exists(land):
        jobs.append((LAND_URL, land))
    xs, ys = _tile_range(bbox, zoom)
    for x in xs:
        for y in ys:
            dest = os.path.join(tile_dir, f"{x}_{y}.png")
            if not os.path.exists(dest):
                jobs.append((TILE_URL.format(z=zoom, x=x, y=y), dest))
    print(f"Downloading {len(jobs)} files into {cache_dir} ...")
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda j: _fetch(*j), jobs))
    print(status(cache_dir, zoom, bbox))


def status(cache_dir: str = CACHE_DIR, zoom: int = DEM_ZOOM, bbox=DEM_BBOX) -> str:
    xs, ys = _tile_range(bbox, zoom)
    n_tiles = len(glob.glob(os.path.join(cache_dir, f"terrarium_z{zoom}", "*_*.png")))
    land = os.path.exists(os.path.join(cache_dir, LAND_FILE))
    return f"land mask: {'ok' if land else 'missing'}; DEM tiles: {n_tiles}/{len(xs) * len(ys)}"


# ----------------------------------------------------------------------------- data access
def load_dem_mosaic(cache_dir: str = CACHE_DIR, zoom: int = DEM_ZOOM):
    """Mosaic of the cached Terrarium tiles: ``(elevation_m, x0, y0)`` in tile pixels."""
    from PIL import Image

    files = glob.glob(os.path.join(cache_dir, f"terrarium_z{zoom}", "*_*.png"))
    if not files:
        raise SitePriorDataMissing(
            f"No DEM tiles in {cache_dir}/terrarium_z{zoom}. "
            "Run `python -m src.site_prior download` first."
        )
    xy = [tuple(map(int, re.findall(r"(\d+)_(\d+)\.png$", f)[0])) for f in files]
    xs, ys = sorted({a for a, _ in xy}), sorted({b for _, b in xy})
    elev = np.zeros(((ys[-1] - ys[0] + 1) * 256, (xs[-1] - xs[0] + 1) * 256), np.float32)
    for f, (x, y) in zip(files, xy, strict=True):
        im = np.asarray(Image.open(f).convert("RGB")).astype(np.float32)
        r, c = (y - ys[0]) * 256, (x - xs[0]) * 256
        elev[r : r + 256, c : c + 256] = im[..., 0] * 256 + im[..., 1] + im[..., 2] / 256 - 32768
    return elev, xs[0], ys[0]


class Terrain:
    """
    Elevation raster in Web-Mercator tile pixels (Terrarium layout) plus derived layers:
    mean slope (degrees) and ruggedness (std of elevation, m) in a ``window_km`` window.
    ``lat_ref`` is the latitude at which a pixel size is computed (40 N for Iberia).
    """

    def __init__(
        self,
        elev: np.ndarray,
        zoom: int,
        x0: int,
        y0: int,
        window_km: float = 5.0,
        lat_ref: float = 40.0,
    ):
        from scipy.ndimage import uniform_filter

        self.zoom, self.x0, self.y0 = zoom, x0, y0
        e = np.where(elev < 0, 0, elev).astype(np.float64)  # sea / bathymetry -> 0 m
        pix_km = 40075.017 * math.cos(math.radians(lat_ref)) / (2**zoom * 256)
        gy, gx = np.gradient(e, pix_km * 1000)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        k = max(1, int(round(window_km / pix_km))) | 1
        m1, m2 = uniform_filter(e, k), uniform_filter(e**2, k)
        self.layers = {
            "elev_m": e,
            "slope_deg": uniform_filter(slope, k),
            "rugged_m": np.sqrt(np.maximum(m2 - m1**2, 0)),
        }

    @classmethod
    def from_cache(cls, cache_dir: str = CACHE_DIR, zoom: int = DEM_ZOOM) -> "Terrain":
        elev, x0, y0 = load_dem_mosaic(cache_dir, zoom)
        return cls(elev, zoom, x0, y0)

    def _pixels(self, lat, lon):
        n = 2**self.zoom * 256
        lat = np.radians(np.asarray(lat, float))
        px = (np.asarray(lon, float) + 180) / 360 * n - self.x0 * 256
        py = (1 - np.log(np.tan(lat) + 1 / np.cos(lat)) / np.pi) / 2 * n - self.y0 * 256
        h, w = self.layers["elev_m"].shape
        return np.clip(py.astype(int), 0, h - 1), np.clip(px.astype(int), 0, w - 1)

    def sample(self, lat, lon) -> dict:
        i, j = self._pixels(lat, lon)
        return {k: v[i, j] for k, v in self.layers.items()}


class Land:
    """Land polygon in UTM km with fast point-in-polygon and nearest-point queries."""

    def __init__(self, geometry_lonlat):
        import shapely
        from shapely.ops import transform

        def fwd(x, y, z=None):
            p = to_km(y, x)
            return p[:, 0], p[:, 1]

        self.geom = transform(fwd, geometry_lonlat)
        shapely.prepare(self.geom)
        self._inner = {}

    @classmethod
    def from_cache(cls, cache_dir: str = CACHE_DIR, bbox=(-12, 34, 6, 46)) -> "Land":
        import json

        import shapely
        from shapely.geometry import box, shape

        path = os.path.join(cache_dir, LAND_FILE)
        if not os.path.exists(path):
            raise SitePriorDataMissing(
                f"Land mask {path} not found. Run `python -m src.site_prior download` first."
            )
        with open(path) as f:
            feats = json.load(f)["features"]
        clip = box(*bbox)
        geoms = [shape(ft["geometry"]).intersection(clip) for ft in feats]
        return cls(shapely.union_all([g for g in geoms if not g.is_empty]))

    def contains_km(self, xy) -> np.ndarray:
        import shapely

        return shapely.contains_xy(self.geom, xy[:, 0], xy[:, 1])

    def snap_inland_km(self, xy, inland_km: float = 5.0) -> np.ndarray:
        """Move points that are not on land to the nearest point ``inland_km`` inside."""
        import shapely
        from shapely.ops import nearest_points

        if inland_km not in self._inner:
            inner = self.geom.buffer(-inland_km) if inland_km > 0 else self.geom
            self._inner[inland_km] = inner if not inner.is_empty else self.geom
        target = self._inner[inland_km]
        out = np.array(xy, float, copy=True)
        for i in np.where(~self.contains_km(out))[0]:
            q = nearest_points(target, shapely.Point(out[i]))[0]
            out[i] = (q.x, q.y)
        return out


class GeoData:
    """Land mask + terrain, loaded once from the cache (or injected, e.g. in tests)."""

    def __init__(self, land: Land, terrain: Terrain, land_sample_bbox=LAND_SAMPLE_BBOX):
        self.land, self.terrain, self.land_sample_bbox = land, terrain, land_sample_bbox

    @classmethod
    def from_cache(cls, cache_dir: str = CACHE_DIR) -> "GeoData":
        return cls(Land.from_cache(cache_dir), Terrain.from_cache(cache_dir))

    def random_land_points(self, n: int = 20000, seed: int = 0):
        """Uniform random land points inside ``land_sample_bbox`` (Iberia by default)."""
        lon0, lat0, lon1, lat1 = self.land_sample_bbox
        rng = np.random.default_rng(seed)
        lat, lon = rng.uniform(lat0, lat1, 3 * n), rng.uniform(lon0, lon1, 3 * n)
        keep = self.land.contains_km(to_km(lat, lon))
        if self.land_sample_bbox == LAND_SAMPLE_BBOX:  # drop the French side of the Pyrenees
            keep &= ~((lat > 42.75) & (lon > -1.8))
        return lat[keep][:n], lon[keep][:n]


_GEO_CACHE = {}


def load_geo(cache_dir: str = CACHE_DIR) -> GeoData:
    """Cached ``GeoData.from_cache`` (raises ``SitePriorDataMissing`` if not downloaded)."""
    if cache_dir not in _GEO_CACHE:
        _GEO_CACHE[cache_dir] = GeoData.from_cache(cache_dir)
    return _GEO_CACHE[cache_dir]


# ----------------------------------------------------------------------------- corrections
def _terrain_features(geo: GeoData, lat, lon) -> np.ndarray:
    t = geo.terrain.sample(lat, lon)
    return np.vstack([t["elev_m"] / 1000.0, np.log1p(t["slope_deg"])])


class CoastCorrection:
    """Move sea predictions ``inland_km`` inside the nearest coastline."""

    def __init__(self, geo: GeoData, inland_km: float = 5.0):
        self.geo, self.inland_km = geo, inland_km

    def fit(self, *_):
        return self

    def apply(self, lat, lon):
        xy = self.geo.land.snap_inland_km(to_km(lat, lon), self.inland_km)
        return from_km(xy)


class SitePrior:
    """
    Land / terrain prior (posterior mean over candidate sites), see module docstring.

    Args:
        geo: ``GeoData`` with land mask and terrain.
        lam: weight of the terrain likelihood ratio (0 = land constraint only).
        radius_km / step_km: candidate grid around each prediction.
        mode: ``"mean"`` (posterior mean, recommended) or ``"map"`` (argmax; tested worse).
    """

    def __init__(
        self,
        geo: GeoData,
        lam: float = 0.5,
        radius_km: float = 75.0,
        step_km: float = 2.5,
        mode: str = "mean",
        n_land: int = 5000,
        seed: int = 0,
    ):
        from scipy.stats import gaussian_kde

        self.geo, self.lam, self.mode = geo, lam, mode
        off = np.arange(-radius_km, radius_km + 1e-9, step_km)
        gx, gy = np.meshgrid(off, off)
        grid = np.column_stack([gx.ravel(), gy.ravel()])
        self.grid = grid[np.hypot(grid[:, 0], grid[:, 1]) <= radius_km]
        la, lo = geo.random_land_points(4 * n_land, seed)
        idx = np.random.default_rng(seed).permutation(len(la))[:n_land]
        self.kde_land = gaussian_kde(_terrain_features(geo, la[idx], lo[idx]))
        self.sigma_km, self.kde_city = None, None

    def fit(self, true_lat, true_lon, pred_lat, pred_lon) -> "SitePrior":
        """Calibrate on training cities: residual scale and terrain density of real sites."""
        from scipy.stats import gaussian_kde

        r = to_km(true_lat, true_lon) - to_km(pred_lat, pred_lon)
        self.sigma_km = float(np.sqrt((r**2).sum(axis=1).mean() / 2))
        self.kde_city = gaussian_kde(_terrain_features(self.geo, true_lat, true_lon))
        return self

    def apply(self, lat, lon):
        if self.sigma_km is None:
            raise RuntimeError("SitePrior.fit must be called before apply")
        pts = to_km(lat, lon)
        out = pts.copy()
        for i, p in enumerate(pts):
            cand = p + self.grid
            ok = self.geo.land.contains_km(cand)
            if not ok.any():
                continue
            cand, off = cand[ok], self.grid[ok]
            score = -(off**2).sum(axis=1) / (2 * self.sigma_km**2)
            if self.lam:
                f = _terrain_features(self.geo, *from_km(cand))
                score = score + self.lam * (
                    np.log(self.kde_city(f) + 1e-12) - np.log(self.kde_land(f) + 1e-12)
                )
            if self.mode == "map":
                out[i] = cand[np.argmax(score)]
            else:
                w = np.exp(score - score.max())
                out[i] = (cand * w[:, None]).sum(axis=0) / w.sum()
        return from_km(out)


def make_post(name: str, geo: GeoData | None = None, lam: float = 0.5):
    """Factory used by the experiment runner: ``none`` | ``coast`` | ``prior``."""
    if name == "none":
        return None
    geo = geo or load_geo()
    if name == "coast":
        return CoastCorrection(geo)
    if name == "prior":
        return SitePrior(geo, lam=lam)
    raise ValueError(f"Unknown post-processing {name!r} (use none, coast or prior)")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Land mask / DEM cache for the site prior")
    parser.add_argument("command", choices=["download", "status"])
    parser.add_argument("--cache-dir", default=CACHE_DIR)
    args = parser.parse_args(argv)
    if args.command == "download":
        download(args.cache_dir)
    else:
        print(status(args.cache_dir))


if __name__ == "__main__":
    main()
