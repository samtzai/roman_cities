"""
Land mask and terrain of every region, in the region's own LAEA projection.

The DEM (Terrarium tiles) and the Natural Earth land polygons are cached once for the whole
Mediterranean (stage ``empire_download_geodata``); ``RegionGeo`` crops them to a region, so the
terrain prior of ``src/empire/prior.py`` is learned per region:

    python3 -m src.empire.geo download --cache-dir data/geodata_empire
    python3 -m src.empire.geo status
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box, shape

from src import site_prior
from src.empire.projection import Laea
from src.utils.params import load_params

TILE = 256


class RegionTerrain(site_prior.Terrain):
    """``site_prior.Terrain`` with the pixel size taken at the region's own latitude.

    Same layers as the Hispania terrain (which assumes 40 N); the base class is left unchanged so
    the Hispania stages keep their dvc hashes.
    """

    def __init__(self, elev, zoom, x0, y0, lat_ref: float, window_km: float = 5.0):
        from scipy.ndimage import uniform_filter

        self.zoom, self.x0, self.y0 = zoom, x0, y0
        e = np.where(elev < 0, 0, elev).astype(np.float64)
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


class RegionLand:
    """Land polygon of a region in LAEA km (point-in-polygon only)."""

    def __init__(self, geometry_lonlat, proj: Laea) -> None:
        def fwd(coords: np.ndarray) -> np.ndarray:
            return proj.forward(coords[:, 1], coords[:, 0])

        self.geom = shapely.transform(geometry_lonlat, fwd)
        shapely.prepare(self.geom)

    def contains_km(self, xy: np.ndarray) -> np.ndarray:
        return shapely.contains_xy(self.geom, xy[:, 0], xy[:, 1])


class RegionGeo:
    """Terrain + land of one region, projected with the region's LAEA."""

    def __init__(
        self,
        proj: Laea,
        land: RegionLand,
        terrain: site_prior.Terrain,
        bbox: tuple[float, float, float, float],
    ) -> None:
        self.proj, self.land, self.terrain, self.bbox = proj, land, terrain, bbox

    def random_land_points(self, n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """Uniform random land points inside the region's bounding box."""
        lon0, lat0, lon1, lat1 = self.bbox
        rng = np.random.default_rng(seed)
        lat, lon = rng.uniform(lat0, lat1, 4 * n), rng.uniform(lon0, lon1, 4 * n)
        keep = self.land.contains_km(self.proj.forward(lat, lon))
        return lat[keep][:n], lon[keep][:n]


def _tile_slice(mosaic_origin: tuple[int, int], shape_px: tuple[int, int], bbox, zoom: int):
    """Whole-tile window ``(rows, cols, x0, y0)`` of the mosaic that covers ``bbox``."""
    x0, y0 = mosaic_origin

    def tx(lon: float) -> int:
        return int((lon + 180) / 360 * 2**zoom)

    def ty(lat: float) -> int:
        r = math.radians(lat)
        return int((1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * 2**zoom)

    lon0, lat0, lon1, lat1 = bbox
    xa, xb = max(tx(lon0), x0), min(tx(lon1), x0 + shape_px[1] // TILE - 1)
    ya, yb = max(ty(lat1), y0), min(ty(lat0), y0 + shape_px[0] // TILE - 1)
    rows = slice((ya - y0) * TILE, (yb - y0 + 1) * TILE)
    cols = slice((xa - x0) * TILE, (xb - x0 + 1) * TILE)
    return rows, cols, xa, ya


class EmpireGeo:
    """Whole-empire cache, loaded once; ``region`` builds the ``RegionGeo`` of one region."""

    def __init__(self, cache_dir: str, zoom: int, margin_deg: float = 1.5) -> None:
        self.margin, self.zoom = margin_deg, zoom
        self.elev, self.x0, self.y0 = site_prior.load_dem_mosaic(cache_dir, zoom)
        path = Path(cache_dir) / site_prior.LAND_FILE
        if not path.exists():
            raise site_prior.SitePriorDataMissing(f"{path} not found; run the download stage")
        self._land = json.loads(path.read_text())["features"]
        self._cache: dict[str, RegionGeo] = {}

    def region(self, region_id: str, row) -> RegionGeo:
        """``row``: a ``regions.csv`` row (centre and bounding box)."""
        if region_id not in self._cache:
            m = self.margin
            bbox = (row.lon_min - m, row.lat_min - m, row.lon_max + m, row.lat_max + m)
            rows, cols, xa, ya = _tile_slice((self.x0, self.y0), self.elev.shape, bbox, self.zoom)
            proj = Laea(row.lat0, row.lon0)
            terrain = RegionTerrain(
                self.elev[rows, cols], self.zoom, xa, ya, (row.lat_min + row.lat_max) / 2
            )
            clip = box(*bbox)
            geoms = [shape(f["geometry"]).intersection(clip) for f in self._land]
            land = RegionLand(shapely.union_all([g for g in geoms if not g.is_empty]), proj)
            self._cache[region_id] = RegionGeo(proj, land, terrain, bbox)
        return self._cache[region_id]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=["download", "status"])
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args(argv)
    cfg = load_params()["empire"]["geodata"]
    cache = args.cache_dir or cfg["cache_dir"]
    bbox = tuple(cfg["bbox"])
    if args.command == "download":
        site_prior.download(cache, cfg["zoom"], bbox)
    else:
        print(site_prior.status(cache, cfg["zoom"], bbox))


if __name__ == "__main__":
    main()
