"""
Ptolemy's graticule mapped onto the modern map (runtime helpers, numpy only).

The calculator draws Ptolemy's lines of longitude and latitude where the fitted correction of a
method puts them, exactly like the pipeline figure ``2b_the_grid`` (``src/figures/correction.py``
for Hispania, ``src/empire/figures.py`` for the empire):

* Hispania: meridians 2-21 and parallels 35-46 (every ``step`` degrees), each line mapped with the
  map of every province and kept only inside that province's region: the cell of the nearest
  known site (Voronoi cells of the modern sites, dissolved by province) on land, inside the
  outline of the peninsula. A single linear map has one region: all of it.
* Empire: per modelled region, lines every ``step`` degrees over the extent of its places (floor /
  ceil of their Ptolemy coordinates); the province of a node is that of the nearest place of the
  region in Ptolemy's frame; drawn within ``HULL_KM`` of the convex hull of the region's sites.
  Regions that are not modelled get no grid.

``Calculator.ptolemy_grid`` and ``EmpireCalculator.ptolemy_grid`` use these helpers, and
``calculator/calc.js`` (``gridLines``) does the same arithmetic in the browser
(``tests/test_grid.py`` compares the two). The maps are the final ones of each method, before
the terrain prior (the figures use the mean of the leave-one-out maps, which are practically
the same).
"""

from __future__ import annotations

import numpy as np

# Hispania: Ptolemy's degrees covered (inclusive), and how far the lines run (src/figures)
HISPANIA_LONS = (2, 21)
HISPANIA_LATS = (35, 46)
HISPANIA_LON_SPAN = (1.0, 23.0)  # extent of a parallel
HISPANIA_LAT_SPAN = (34.0, 47.0)  # extent of a meridian
DENSE_DEG = 0.1  # sampling of a line (the figures use ~0.07)
MAJOR_EVERY = 5  # thick, labelled lines

# rough lon/lat outline of the Iberian peninsula + Balearics (src/figures/basemap.py)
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

HULL_KM = 100.0  # empire: the grid is drawn this far around the sites of a region (src/empire)


def degrees(lo: float, hi: float, step: float) -> np.ndarray:
    """Lines from ``lo`` to ``hi`` (inclusive) every ``step`` degrees."""
    n = int(round((hi - lo) / step))
    return lo + step * np.arange(n + 1)


def graticule(lons, lats, lon_span, lat_span, dense: float = DENSE_DEG):
    """
    Ptolemy's meridians and parallels as ``(kind, value, lon, lat)`` polylines (Ptolemy's
    degrees): a meridian runs over ``lat_span``, a parallel over ``lon_span``.
    """
    out = []
    lat_s = degrees(lat_span[0], lat_span[1], dense)
    lon_s = degrees(lon_span[0], lon_span[1], dense)
    for lo in lons:
        out.append(("lon", float(lo), np.full(len(lat_s), float(lo)), lat_s))
    for la in lats:
        out.append(("lat", float(la), lon_s, np.full(len(lon_s), float(la))))
    return out


def in_polygon(x, y, poly) -> np.ndarray:
    """Even-odd point-in-polygon test (``poly``: list of (x, y))."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    inside = np.zeros(x.shape, bool)
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        cross = (y0 > y) != (y1 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xs = (x1 - x0) * (y - y0) / (y1 - y0) + x0
        inside ^= cross & (x < xs)
    return inside


def convex_hull(xy) -> np.ndarray:
    """Convex hull (Andrew's monotone chain), counter-clockwise ``(m, 2)``."""
    pts = sorted({(float(a), float(b)) for a, b in np.asarray(xy, float)})
    if len(pts) < 3:
        return np.asarray(pts)

    def half(points):
        h: list[tuple[float, float]] = []
        for p in points:
            while len(h) >= 2 and (
                (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])
                <= 0
            ):
                h.pop()
            h.append(p)
        return h

    lower, upper = half(pts), half(pts[::-1])
    return np.asarray(lower[:-1] + upper[:-1])


def dist_to_hull(xy, hull) -> np.ndarray:
    """Distance of points to a convex polygon (0 inside), same units as the input."""
    xy = np.asarray(xy, float)
    n = len(hull)
    if n < 3:
        d = xy[:, None, :] - np.asarray(hull, float)[None, :, :]
        return np.min(np.hypot(d[..., 0], d[..., 1]), axis=1)
    inside = in_polygon(xy[:, 0], xy[:, 1], [tuple(p) for p in hull])
    best = np.full(len(xy), np.inf)
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        ab = b - a
        t = np.clip(((xy - a) @ ab) / max(float(ab @ ab), 1e-300), 0.0, 1.0)
        proj = a + t[:, None] * ab
        best = np.minimum(best, np.hypot(*(xy - proj).T))
    return np.where(inside, 0.0, best)
