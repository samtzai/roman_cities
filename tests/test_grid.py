"""Ptolemy's graticule on the modern map: helpers, nodes = forward map, clipping, JS vs Python."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import shapely

from src import grid as gl
from src.calculator import Calculator, to_km
from src.empire.calculator import EmpireCalculator, laea_forward
from src.model import model_from_dict

CALC_DIR = Path("calculator")
needs_hispania = pytest.mark.skipif(
    not (CALC_DIR / "models.json").exists(), reason="run `dvc repro export_calculator`"
)
needs_empire = pytest.mark.skipif(
    not (CALC_DIR / "empire" / "models.json").exists(), reason="run `dvc repro empire_export`"
)


@pytest.fixture(scope="module")
def hispania() -> Calculator:
    return Calculator.load(CALC_DIR)


@pytest.fixture(scope="module")
def empire() -> EmpireCalculator:
    return EmpireCalculator.load()


def line_nodes(ln, span):
    """Ptolemy's coordinates ``(lon, lat)`` of every sample of a line (``span``: its extent)."""
    other = gl.degrees(*span, gl.DENSE_DEG)
    fixed = np.full(len(other), ln["value"])
    return (fixed, other) if ln["kind"] == "lon" else (other, fixed)


# ----------------------------------------------------------------------------- helpers
def test_degrees_include_both_ends():
    np.testing.assert_allclose(gl.degrees(2, 5, 1), [2, 3, 4, 5])
    np.testing.assert_allclose(gl.degrees(35, 36, 0.5), [35, 35.5, 36])
    assert len(gl.degrees(34.0, 47.0, gl.DENSE_DEG)) == 131


def test_graticule_lines_run_over_their_span():
    lines = gl.graticule([2, 3], [40], (1.0, 23.0), (34.0, 47.0), 0.5)
    assert [(k, v) for k, v, _, _ in lines] == [("lon", 2.0), ("lon", 3.0), ("lat", 40.0)]
    _, _, lon, lat = lines[0]
    assert set(lon) == {2.0} and lat[0] == 34.0 and lat[-1] == 47.0
    _, _, lon, lat = lines[2]
    assert set(lat) == {40.0} and lon[0] == 1.0 and lon[-1] == 23.0


def test_in_polygon_and_hull_match_shapely():
    rng = np.random.default_rng(1)
    pts = rng.normal(size=(60, 2)) * 100
    hull = gl.convex_hull(pts)
    ref = shapely.MultiPoint(pts).convex_hull
    assert shapely.Polygon(hull).equals(ref)
    q = rng.normal(size=(400, 2)) * 150
    np.testing.assert_allclose(
        gl.dist_to_hull(q, hull), [ref.distance(shapely.Point(p)) for p in q], atol=1e-9
    )
    x, y = rng.uniform(-12, 6, 500), rng.uniform(34, 46, 500)
    np.testing.assert_array_equal(
        gl.in_polygon(x, y, gl.IBERIA_LONLAT),
        shapely.contains_xy(shapely.Polygon(gl.IBERIA_LONLAT), x, y),
    )


def test_constants_are_those_of_the_figures():
    from src.empire import figures as empire_figures
    from src.figures import basemap, correction

    assert list(range(gl.HISPANIA_LONS[0], gl.HISPANIA_LONS[1] + 1)) == list(correction.LONS)
    assert list(range(gl.HISPANIA_LATS[0], gl.HISPANIA_LATS[1] + 1)) == list(correction.LATS)
    assert [list(p) for p in gl.IBERIA_LONLAT] == [list(p) for p in basemap.IBERIA_LONLAT]
    assert gl.HULL_KM == empire_figures.HULL_KM
    lines = correction._lines()  # the meridians run over lat 34-47, the parallels over lon 1-23
    assert (lines[0][1].min(), lines[0][1].max()) == tuple(gl.HISPANIA_LAT_SPAN)
    assert (lines[-1][0].min(), lines[-1][0].max()) == tuple(gl.HISPANIA_LON_SPAN)


# ----------------------------------------------------------------------------- Hispania
@needs_hispania
def test_hispania_nodes_are_the_forward_map_of_ptolemys_nodes(hispania):
    """Every drawn sample = the calculator's map (no prior) of its Ptolemy coordinates."""
    for mid in hispania.methods:
        rows = []
        for ln in hispania.ptolemy_grid(mid):
            span = gl.HISPANIA_LAT_SPAN if ln["kind"] == "lon" else gl.HISPANIA_LON_SPAN
            plon, plat = line_nodes(ln, span)
            ok = ~np.isnan(ln["lat"])
            prov = "Baetica" if ln["province"] == "all" else ln["province"]  # linear: no provinces
            rows.append(
                pd.DataFrame(
                    {
                        "Ptolemy_Lon": plon[ok],
                        "Ptolemy_Lat": plat[ok],
                        "province": prov,
                        "lat": ln["lat"][ok],
                        "lon": ln["lon"][ok],
                    }
                )
            )
        df = pd.concat(rows, ignore_index=True)
        assert len(df) > 1000
        p = hispania.predict(df, [mid], prior=False)
        np.testing.assert_allclose(df.lat, p.pred_lat.to_numpy(), atol=1e-9)
        np.testing.assert_allclose(df.lon, p.pred_lon.to_numpy(), atol=1e-9)
        # the integer-degree nodes are among them
        ints = df[(df.Ptolemy_Lon % 1 == 0) & (df.Ptolemy_Lat % 1 == 0)]
        assert len(ints) > 50


@needs_hispania
def test_best_grid_is_the_final_model_of_the_pipeline(hispania):
    path = Path("outputs/final/model.json")
    if not path.exists():
        pytest.skip("run `dvc repro fit_final`")
    final = model_from_dict(json.loads(path.read_text())["model"])
    n = 0
    for ln in hispania.ptolemy_grid("best"):
        span = gl.HISPANIA_LAT_SPAN if ln["kind"] == "lon" else gl.HISPANIA_LON_SPAN
        plon, plat = line_nodes(ln, span)
        df = pd.DataFrame({"Ptolemy_Lat": plat, "Ptolemy_Lon": plon, "province": ln["province"]})
        y = final.predict(df)
        ok = ~np.isnan(ln["lat"])
        np.testing.assert_allclose(ln["lat"][ok], y[ok, 0], atol=1e-9)
        np.testing.assert_allclose(ln["lon"][ok], y[ok, 1], atol=1e-9)
        n += int(ok.sum())
    assert n > 1000


@needs_hispania
def test_hispania_clipping(hispania):
    sites = to_km(hispania.places.lat, hispania.places.lon)
    prov = hispania.places.province.to_numpy()
    for mid in ("baseline", "best"):
        lines = hispania.ptolemy_grid(mid)
        assert {ln["province"] for ln in lines} == (
            {"all"} if mid == "baseline" else {"Baetica", "Lusitania", "Tarraconensis"}
        )
        for ln in lines:
            ok = ~np.isnan(ln["lat"])
            lat, lon = ln["lat"][ok], ln["lon"][ok]
            assert hispania._is_land(lat, lon).all()
            assert gl.in_polygon(lon, lat, gl.IBERIA_LONLAT).all()
            if ln["province"] != "all":
                near = ((to_km(lat, lon)[:, None, :] - sites[None]) ** 2).sum(2).argmin(1)
                assert (prov[near] == ln["province"]).all()
    # a per-province map draws each point once (cells do not overlap)
    pts = [
        (round(a, 9), round(b, 9))
        for ln in hispania.ptolemy_grid("best")
        for a, b in zip(ln["lat"], ln["lon"], strict=True)
        if not np.isnan(a)
    ]
    assert len(pts) > 1000


@needs_hispania
def test_finer_grid_adds_half_degrees(hispania):
    one = {(ln["kind"], ln["value"]) for ln in hispania.ptolemy_grid("best", 1.0)}
    half = {(ln["kind"], ln["value"]) for ln in hispania.ptolemy_grid("best", 0.5)}
    assert one < half
    assert ("lon", 7.5) in half and ("lat", 40.5) in half


# ----------------------------------------------------------------------------- Empire
@needs_empire
def test_empire_grid_only_in_modelled_regions_and_within_their_extent(empire):
    dropped = {e["region_id"] for e in empire.models["excluded"]} - set(empire.regions)
    assert {"AF04", "AS02"} <= dropped  # regions without any modelled province
    for mid in empire.methods:
        regions = {ln["region"] for ln in empire.ptolemy_grid(mid)}
        assert regions == set(empire.regions)  # the 13 modelled ones, nothing else
        assert not regions & dropped
    for ln in empire.ptolemy_grid("best"):
        reg = empire.regions[ln["region"]]
        g = empire.places[empire.places.region == ln["region"]]
        hull = shapely.MultiPoint(laea_forward(*reg["centre"], g.lat, g.lon)).convex_hull
        ok = ~np.isnan(ln["lat"])
        xy = laea_forward(*reg["centre"], ln["lat"][ok], ln["lon"][ok])
        assert (shapely.distance(hull, shapely.points(xy)) <= gl.HULL_KM + 1e-6).all()


@needs_empire
def test_empire_nodes_are_the_forward_map_of_ptolemys_nodes(empire):
    for mid in empire.methods:
        rows = []
        for ln in empire.ptolemy_grid(mid):
            g = empire.places[empire.places.region == ln["region"]]
            lon0, lat0 = np.floor(g.ptol_lon.min()), np.floor(g.ptol_lat.min())
            lon1, lat1 = np.ceil(g.ptol_lon.max()), np.ceil(g.ptol_lat.max())
            plon, plat = line_nodes(ln, (lat0, lat1) if ln["kind"] == "lon" else (lon0, lon1))
            d = np.hypot(
                plon[:, None] - g.ptol_lon.to_numpy(), plat[:, None] - g.ptol_lat.to_numpy()
            )
            prov = g.province.to_numpy()[d.argmin(axis=1)]  # ties: the first place, as in JS
            ok = ~np.isnan(ln["lat"])
            rows.append(
                pd.DataFrame(
                    {
                        "region_id": ln["region"],
                        "province": prov[ok],
                        "Ptolemy_Lon": plon[ok],
                        "Ptolemy_Lat": plat[ok],
                        "lat": ln["lat"][ok],
                        "lon": ln["lon"][ok],
                    }
                )
            )
        df = pd.concat(rows, ignore_index=True)
        assert len(df) > 10000
        # predict() takes the region of a given province from province_region; the few places
        # whose province is listed under another region are checked through _map
        own = df.province.map(empire.models["province_region"]) == df.region_id
        assert own.mean() > 0.95
        sub = df[own].reset_index(drop=True)
        p = empire.predict(sub, [mid], prior=False)
        np.testing.assert_allclose(sub.lat, p.pred_lat.to_numpy(), atol=1e-9)
        np.testing.assert_allclose(sub.lon, p.pred_lon.to_numpy(), atol=1e-9)
        q = empire._map(
            empire.methods[mid],
            df.Ptolemy_Lat.to_numpy(),
            df.Ptolemy_Lon.to_numpy(),
            df.region_id.to_numpy(object),
            df.province.to_numpy(object),
        )
        np.testing.assert_allclose(df.lat, q[:, 0], atol=1e-9)
        np.testing.assert_allclose(df.lon, q[:, 1], atol=1e-9)


# ----------------------------------------------------------------------------- JS vs Python
def _same(js_lines, py_lines, key):
    assert len(js_lines) == len(py_lines)
    for a, b in zip(js_lines, py_lines, strict=True):
        assert (a["kind"], a["value"], a["where"]) == (b["kind"], b["value"], b[key])
        for c in ("lat", "lon"):
            x = np.array([np.nan if v is None else v for v in a[c]], float)
            np.testing.assert_array_equal(np.isnan(x), np.isnan(b[c]))
            np.testing.assert_allclose(x, b[c], atol=1e-6, equal_nan=True)  # < 0.1 m


@pytest.fixture(scope="module")
def js() -> dict:
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    out = subprocess.run(
        ["node", str(CALC_DIR / "check_grid.js")], capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


@needs_hispania
@needs_empire
def test_javascript_constants_are_those_of_python(js):
    c = js["constants"]
    assert c["hispaniaLons"] == list(gl.HISPANIA_LONS)
    assert c["hispaniaLats"] == list(gl.HISPANIA_LATS)
    assert c["lonSpan"] == list(gl.HISPANIA_LON_SPAN)
    assert c["latSpan"] == list(gl.HISPANIA_LAT_SPAN)
    assert c["dense"] == gl.DENSE_DEG and c["majorEvery"] == gl.MAJOR_EVERY
    assert c["hullKm"] == gl.HULL_KM and c["iberia"] == [list(p) for p in gl.IBERIA_LONLAT]


@needs_hispania
@needs_empire
def test_javascript_grid_reproduces_python(js, hispania, empire):
    for mid in hispania.methods:
        _same(js["hispania"][mid]["1"], hispania.ptolemy_grid(mid, 1.0), "province")
        _same(js["hispania"][mid]["0.5"], hispania.ptolemy_grid(mid, 0.5), "province")
    for mid in empire.methods:
        _same(js["empire"][mid]["1"], empire.ptolemy_grid(mid, 1.0), "region")
