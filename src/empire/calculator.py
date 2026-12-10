"""
Empire calculator (runtime, no pipeline dependencies): Ptolemy's coordinates -> modern ones for
the viable regions of the Roman Empire.

The bundle of the ``empire_export`` stage (``calculator/empire/models.json`` and
``prior_grids.bin``) holds everything needed; ``calculator/calc.js`` (``EmpireCalculator``) does
the same arithmetic in the browser and ``tests/test_empire_calculator.py`` checks both against
each other on every place of the dataset.

    from src.empire.calculator import EmpireCalculator
    calc = EmpireCalculator.load()
    calc.predict_one(7.5, 40.0, ["baseline", "best"])            # region found automatically
    calc.predict_one(7.5, 40.0, region="EU03")                   # or chosen by hand

Region and province of a new point: the majority of its ``k`` nearest known places in Ptolemy's
frame (longitude scaled by cos 40 deg; ties go to the closest). The known places include those
of the regions that are **not modelled** (outside the Empire, or too few places): a point that
falls there gets ``modelled = False`` and no prediction, unless a region is chosen by hand.

Only numpy and pandas (and ``src.calculator``, which is self-contained) are needed, so this also
works from the installed wheel (``roman_cities.empire.calculator``).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .. import grid as grid_lib
from ..calculator import Calculator, haversine_km, parse_angle
from ..candidates import modern_vote as candidates_vote
from ..method_ellipse import ellipse_columns

CENTER = np.array([15.0, 38.0])  # (lon, lat) centring of Ptolemy's coordinates (EmpireAffine)
LON_SCALE = math.cos(math.radians(40.0))
EARTH_RADIUS_KM = 6371.0088
KM_PER_DEG = math.pi / 180.0 * EARTH_RADIUS_KM


def laea_forward(lat0: float, lon0: float, lat, lon) -> np.ndarray:
    """Spherical Lambert azimuthal equal-area, ``(n, 2)`` (x, y) km (``projection.Laea``)."""
    phi, lam = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    p0, dl = math.radians(lat0), lam - math.radians(lon0)
    k = np.sqrt(2.0 / (1.0 + math.sin(p0) * np.sin(phi) + math.cos(p0) * np.cos(phi) * np.cos(dl)))
    x = EARTH_RADIUS_KM * k * np.cos(phi) * np.sin(dl)
    y = EARTH_RADIUS_KM * k * (math.cos(p0) * np.sin(phi) - math.sin(p0) * np.cos(phi) * np.cos(dl))
    return np.column_stack([x, y])


def laea_inverse(lat0: float, lon0: float, xy) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of ``laea_forward``: ``(lat, lon)`` degrees."""
    xy = np.asarray(xy, float)
    x, y = xy[:, 0] / EARTH_RADIUS_KM, xy[:, 1] / EARTH_RADIUS_KM
    rho = np.hypot(x, y)
    c = 2.0 * np.arcsin(np.clip(rho / 2.0, 0.0, 1.0))
    p0 = math.radians(lat0)
    safe = np.where(rho == 0, 1.0, rho)
    phi = np.arcsin(np.clip(np.cos(c) * math.sin(p0) + y * np.sin(c) * math.cos(p0) / safe, -1, 1))
    lam = math.radians(lon0) + np.arctan2(
        x * np.sin(c), rho * math.cos(p0) * np.cos(c) - y * math.sin(p0) * np.sin(c)
    )
    return np.degrees(phi), np.degrees(lam)


def _ptolemy_xy(lat, lon) -> np.ndarray:
    return np.column_stack([np.asarray(lat, float), np.asarray(lon, float) * LON_SCALE])


class EmpireCalculator(Calculator):
    """Loads ``models.json`` + ``prior_grids.bin`` of the empire bundle (see module doc)."""

    empire = True

    def __init__(self, models: dict[str, Any], grid: np.ndarray | None = None) -> None:
        self.models = models
        self.methods = {m["id"]: m for m in models["methods"]}
        self.regions = {r["id"]: r for r in models["regions"]}
        self.rule_k = int(models["rule"]["k"])
        self.places = pd.DataFrame(models["places"])
        ex = pd.DataFrame(
            models["not_modelled"], columns=["ptol_lat", "ptol_lon", "region", "province", "why"]
        )
        self.reasons = models["reasons"]
        # every known place (modelled first, so that indices 0..n-1 are ``self.places``)
        self._all = pd.concat(
            [
                self.places[["ptol_lat", "ptol_lon", "region", "province"]].assign(why=-1),
                ex,
            ],
            ignore_index=True,
        )
        self._xy = _ptolemy_xy(self._all.ptol_lat, self._all.ptol_lon)
        self.refs = {
            k: {"xy": _ptolemy_xy(v["lat"], v["lon"]), "err": np.asarray(v["err"], float)}
            for k, v in models["refs"].items()
        }
        self.grid = grid
        self.raster = models["raster"]

    # -- loading
    @classmethod
    def default_dir(cls) -> Path:
        """``calculator/empire/`` of the repository, or the data folder of the installed wheel."""
        here = Path(__file__).resolve().parent
        for cand in (here.parents[1] / "calculator" / "empire", here.parent / "data" / "empire"):
            if (cand / "models.json").exists():
                return cand
        raise FileNotFoundError(
            "calculator/empire/models.json not found; run `dvc repro empire_export`"
        )

    @classmethod
    def load(cls, folder: str | Path | None = None) -> EmpireCalculator:
        folder = Path(folder) if folder else cls.default_dir()
        models = json.loads((folder / "models.json").read_text(encoding="utf-8"))
        raw = np.frombuffer((folder / models["raster"]["file"]).read_bytes(), np.uint8)
        calc = cls(models, raw)
        calc.folder = folder
        return calc

    # -- region and province
    def assign(self, lat, lon, region=None, province=None, exclude=None) -> pd.DataFrame:
        """
        Region, province and whether the place is modelled, per point.

        ``province`` (a modelled province) fixes both; ``region`` (a modelled region) restricts the
        vote to the places of that region; otherwise the vote is over all known places.
        ``exclude`` gives, per point, the index of a known place to leave out (leave-one-out).
        """
        lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
        n = len(lat)
        reg = np.broadcast_to(np.asarray(region, dtype=object), (n,)).copy()
        prov = np.broadcast_to(np.asarray(province, dtype=object), (n,)).copy()
        a_reg, a_prov = self._all.region.to_numpy(object), self._all.province.to_numpy(object)
        a_why = self._all.why.to_numpy()
        xy = _ptolemy_xy(lat, lon)
        d = np.sqrt(((xy[:, None, :] - self._xy[None, :, :]) ** 2).sum(axis=2))
        if exclude is not None:
            d[np.arange(n), np.asarray(exclude)] = np.inf
        out_r, out_p, why = [], [], []
        for i in range(n):
            if prov[i] is not None and not _isnan(prov[i]):
                r = self.models["province_region"].get(prov[i])
                out_r.append(r), out_p.append(prov[i]), why.append(-1 if r else 0)
                continue
            di = d[i].copy()
            if reg[i] is not None and not _isnan(reg[i]):
                di[(a_reg != reg[i]) | (a_why >= 0)] = np.inf
            idx = np.argsort(di, kind="stable")[: self.rule_k]
            idx = idx[np.isfinite(di[idx])]
            votes: dict[str, int] = {}
            for j in idx:
                p = a_prov[j]
                votes[p] = votes.get(p, 0) + 1
            top = max(votes.values())
            j = next(j for j in idx if votes[a_prov[j]] == top)
            out_r.append(a_reg[j])
            out_p.append(a_prov[j])
            why.append(int(a_why[j]))
        return pd.DataFrame({"region": out_r, "province": out_p, "why": why})

    # -- model
    def _map(self, m: dict[str, Any], lat, lon, region, province) -> np.ndarray:
        x = np.column_stack(
            [np.ones(len(lat)), np.asarray(lon) - CENTER[0], np.asarray(lat) - CENTER[1]]
        )
        g = x @ np.asarray(m["global"], float)
        out = np.column_stack([g[:, 1], g[:, 0]])  # (lat, lon)
        for r, b in m["regions"].items():
            s = region == r
            if not s.any():
                continue
            xy = (x[s] @ np.asarray(b, float)) * KM_PER_DEG
            ps = province[s]
            for p in set(ps):
                coef = m["provinces"].get(f"{r}|{p}")
                if coef is not None:
                    xy[ps == p] = (x[s][ps == p] @ np.asarray(coef, float)) * KM_PER_DEG
            la, lo = laea_inverse(*self.regions[r]["centre"], xy)
            out[s] = np.column_stack([la, lo])
        return out

    # -- Ptolemy's graticule on the modern map
    def ptolemy_grid(
        self, method: str, step: float = 1.0, dense: float = grid_lib.DENSE_DEG
    ) -> list[dict[str, Any]]:
        """
        Ptolemy's meridians and parallels as warped by ``method``, region by region (see
        ``src/grid.py``): over the extent of the region's places, with the province of the nearest
        place of the region in Ptolemy's frame, drawn within ``HULL_KM`` of the convex hull of the
        region's sites. Regions that are not modelled are not drawn. Polylines
        ``{"kind", "value", "region", "lat", "lon"}`` in modern degrees (``NaN`` = outside).
        """
        m = self.methods[method]
        out = []
        for rid, reg in self.regions.items():
            g = self.places[self.places.region == rid]
            ptol = g[["ptol_lon", "ptol_lat"]].to_numpy(float)
            lon0, lon1 = np.floor(ptol[:, 0].min()), np.ceil(ptol[:, 0].max())
            lat0, lat1 = np.floor(ptol[:, 1].min()), np.ceil(ptol[:, 1].max())
            hull = grid_lib.convex_hull(laea_forward(*reg["centre"], g.lat, g.lon))
            prov_of = g.province.to_numpy(object)
            lines = grid_lib.graticule(
                grid_lib.degrees(lon0, lon1, step),
                grid_lib.degrees(lat0, lat1, step),
                (lon0, lon1),
                (lat0, lat1),
                dense,
            )
            for kind, value, plon, plat in lines:
                d = (np.column_stack([plon, plat])[:, None, :] - ptol[None, :, :]) ** 2
                prov = prov_of[np.argmin(d.sum(2), axis=1)]
                pred = self._map(m, plat, plon, np.full(len(plat), rid, dtype=object), prov)
                keep = (
                    grid_lib.dist_to_hull(
                        laea_forward(*reg["centre"], pred[:, 0], pred[:, 1]), hull
                    )
                    <= grid_lib.HULL_KM
                )
                if not keep.any():
                    continue
                out.append(
                    {
                        "kind": kind,
                        "value": value,
                        "region": rid,
                        "lat": np.where(keep, pred[:, 0], np.nan),
                        "lon": np.where(keep, pred[:, 1], np.nan),
                    }
                )
        return out

    def _prior(self, m: dict[str, Any], lat, lon, region) -> tuple[np.ndarray, np.ndarray]:
        """Regional terrain prior on the precomputed rasters (nearest cell; sea = excluded)."""
        p = m["prior"]
        off = np.arange(-p["radius_km"], p["radius_km"] + 1e-9, p["step_km"])
        gx, gy = np.meshgrid(off, off)
        cells = np.column_stack([gx.ravel(), gy.ravel()])
        cells = cells[np.hypot(cells[:, 0], cells[:, 1]) <= p["radius_km"]]
        out_lat, out_lon = np.asarray(lat, float).copy(), np.asarray(lon, float).copy()
        for r, sigma in p["sigma_km"].items():
            sel = np.where(region == r)[0]
            if not len(sel):
                continue
            rd = self.raster["regions"][r]
            lat0, lon0 = self.regions[r]["centre"]
            t_lut = np.concatenate(
                [
                    [np.nan],
                    rd["t_min"] + (np.arange(1, 256) - 1) / 254.0 * (rd["t_max"] - rd["t_min"]),
                ]
            )
            grid = self.grid[rd["offset"] : rd["offset"] + rd["nrows"] * rd["ncols"]]
            grid = grid.reshape(rd["nrows"], rd["ncols"])
            pts = laea_forward(lat0, lon0, out_lat[sel], out_lon[sel])
            for i, c in zip(sel, pts, strict=True):
                cand = c + cells
                la, lo = laea_inverse(lat0, lon0, cand)
                row = np.floor((rd["lat_max"] - la) / rd["d_lat"]).astype(int)
                col = np.floor((lo - rd["lon_min"]) / rd["d_lon"]).astype(int)
                ok = (row >= 0) & (row < rd["nrows"]) & (col >= 0) & (col < rd["ncols"])
                t = np.full(len(cand), np.nan)
                t[ok] = t_lut[grid[row[ok], col[ok]]]
                ok = ~np.isnan(t)
                if not ok.any():
                    continue
                score = -(cells[ok] ** 2).sum(axis=1) / (2 * sigma**2) + t[ok]
                w = np.exp(score - score.max())
                mean = (cand[ok] * w[:, None]).sum(axis=0) / w.sum()
                la1, lo1 = laea_inverse(lat0, lon0, mean[None, :])
                out_lat[i], out_lon[i] = la1[0], lo1[0]
        return out_lat, out_lon

    def predict(
        self,
        df: pd.DataFrame,
        methods: list[str] | None = None,
        prior: bool = True,
        region: str | None = None,
        exclude=None,
    ) -> pd.DataFrame:
        """
        Long table (one row per input row and method).

        ``df`` needs ``Ptolemy_Lat`` and ``Ptolemy_Lon``; optional: ``region_id`` and
        ``province`` (else assigned by the rule or by ``region``), ``recension_gap_deg``,
        ``confidence`` (``probable`` / ``uncertain`` widen the radii). Rows that are not modelled
        have NaN positions (``modelled`` False, ``why`` gives the reason).
        """
        lat, lon = df.Ptolemy_Lat.to_numpy(float), df.Ptolemy_Lon.to_numpy(float)
        reg_in = df["region_id"].to_numpy(object) if "region_id" in df else region
        prov_in = df["province"].to_numpy(object) if "province" in df else None
        a = self.assign(lat, lon, reg_in, prov_in, exclude)
        reg, prov = a.region.to_numpy(object), a.province.to_numpy(object)
        modelled = np.array([r in self.regions for r in reg]) & (a.why.to_numpy() < 0)
        gap = (
            df.get("recension_gap_deg", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy(float)
        )
        conf = df.get("confidence", pd.Series("curated", index=df.index))
        low = conf.isin(["probable", "uncertain"]).to_numpy(float)
        zero = np.zeros(len(df))
        rows = []
        for mid in methods or list(self.methods):
            m = self.methods[mid]
            plat, plon = np.full(len(df), np.nan), np.full(len(df), np.nan)
            if modelled.any():
                s = np.where(modelled)[0]
                pred = self._map(m, lat[s], lon[s], reg[s], prov[s])
                pl, po = pred[:, 0], pred[:, 1]
                if prior and m.get("prior"):
                    pl, po = self._prior(m, pl, po, reg[s])
                plat[s], plon[s] = pl, po
            res = self._radii(m, lat, lon, gap, zero, low)
            res.loc[~modelled, ["radius_80", "radius_90"]] = np.nan
            res.loc[~modelled, "confidence_level"] = None
            res = pd.concat([res, ellipse_columns(m, regions=reg)], axis=1)
            res.insert(0, "pred_lon", plon)
            res.insert(0, "pred_lat", plat)
            res.insert(0, "modelled", modelled)
            res.insert(0, "province", prov)
            res.insert(0, "region", reg)
            res.insert(0, "method", mid)
            res.insert(0, "row", np.arange(len(df)))
            rows.append(res)
        return pd.concat(rows, ignore_index=True)

    def predict_one(
        self,
        ptolemy_lon,
        ptolemy_lat,
        methods: list[str] | None = None,
        prior: bool = True,
        region: str | None = None,
    ) -> pd.DataFrame:
        """One place; the coordinates are numbers or strings such as ``'7½'`` or ``"7 30'"``."""
        lon = ptolemy_lon if isinstance(ptolemy_lon, int | float) else parse_angle(ptolemy_lon)
        lat = ptolemy_lat if isinstance(ptolemy_lat, int | float) else parse_angle(ptolemy_lat)
        df = pd.DataFrame({"Ptolemy_Lat": [float(lat)], "Ptolemy_Lon": [float(lon)]})
        return self.predict(df, methods, prior, region).drop(columns="row")

    def convert_table(
        self,
        table: pd.DataFrame,
        lon_col: str = "ptolemy_lon",
        lat_col: str = "ptolemy_lat",
        methods: list[str] | None = None,
        prior: bool = True,
        region: str | None = None,
    ) -> pd.DataFrame:
        """
        Batch conversion of a table with Ptolemy's longitude and latitude (numbers or strings in
        any notation of ``parse_angle``). Adds ``region``, ``province``, ``modelled`` and, per
        method, ``<id>_lat``, ``<id>_lon``, ``<id>_r80``, ``<id>_r90`` and ``<id>_level``.
        Rows that cannot be read get NaN and the reason in ``error``.
        """
        out = table.copy()
        lon, lat, err = [], [], []
        for a, b in zip(table[lon_col], table[lat_col], strict=True):
            try:
                lon.append(a if isinstance(a, int | float) else parse_angle(a))
                lat.append(b if isinstance(b, int | float) else parse_angle(b))
                err.append("")
            except ValueError as e:
                lon.append(np.nan), lat.append(np.nan), err.append(str(e))
        ok = ~np.isnan(lon) & ~np.isnan(lat)
        out["error"] = err
        ids = methods or list(self.methods)
        for col in ("region", "province", "modelled"):
            out[col] = None
        if ok.any():
            df = pd.DataFrame(
                {"Ptolemy_Lat": np.asarray(lat)[ok], "Ptolemy_Lon": np.asarray(lon)[ok]}
            )
            long = self.predict(df, ids, prior, region)
            first = long[long.method == ids[0]]
            for col in ("region", "province", "modelled"):
                out.loc[ok, col] = first[col].to_numpy()
            for mid in ids:
                p = long[long.method == mid]
                for col, name in (
                    ("pred_lat", "lat"),
                    ("pred_lon", "lon"),
                    ("radius_80", "r80"),
                    ("radius_90", "r90"),
                    ("confidence_level", "level"),
                ):
                    out[f"{mid}_{name}"] = np.nan if name != "level" else None
                    out.loc[ok, f"{mid}_{name}"] = p[col].to_numpy()
        return out

    # -- candidate finder, inverse and prompt (``src/candidates.py``): empire hooks
    def _modern_reference(self) -> dict[str, list]:
        """Known places with modern coordinates: the modelled ones, then the not modelled."""
        out = self.catalogue.data["outside"]
        n = len(self.places)
        return {
            "lat": self.places.lat.tolist() + [o[0] for o in out],
            "lon": self.places.lon.tolist() + [o[1] for o in out],
            "region": self.places.region.tolist() + [o[2] for o in out],
            "province": self.places.province.tolist() + [o[3] for o in out],
            "why": [-1] * n + [int(o[4]) for o in out],
        }

    def _inverse_assignment(self, lat, lon, province, region) -> dict[str, Any]:
        if province:
            r = self.models["province_region"].get(province)
            return {"region": r, "province": province, "modelled": r in self.regions, "why": -1}
        if region:
            ref = self._modern_reference()
            mask = [r == region and w < 0 for r, w in zip(ref["region"], ref["why"], strict=True)]
            idx = np.where(mask)[0]
            j = idx[
                candidates_vote(
                    lat, lon, np.asarray(ref["lat"])[idx], np.asarray(ref["lon"])[idx],
                    [ref["province"][i] for i in idx], int(self.catalogue.data["rule_modern"]["k"]),
                )
            ]  # fmt: skip
            return {"region": region, "province": ref["province"][j], "modelled": True, "why": -1}
        return self.assign_modern(lat, lon)

    def _affine_parts(self, m: dict[str, Any], lat: float, lon: float, a: dict[str, Any]):
        r = a["region"]
        if r not in m["regions"]:
            b = np.asarray(m["global"], float)
            sx = 1.0 / (KM_PER_DEG * math.cos(math.radians(lat)))
            return b[1:].T, b[0], np.array([lon, lat]), tuple(CENTER), (sx, 1.0 / KM_PER_DEG)
        b = np.asarray(m["provinces"].get(f"{r}|{a['province']}", m["regions"][r]), float)
        xy = laea_forward(*self.regions[r]["centre"], [lat], [lon])[0] / KM_PER_DEG
        return b[1:].T, b[0], xy, tuple(CENTER), (1.0 / KM_PER_DEG, 1.0 / KM_PER_DEG)

    def _area_text(self) -> str:
        return f"Roman Empire ({len(self.regions)} regional maps of the Geography)"

    def _where_text(self, region, province) -> str:
        return (
            f"{self.regions[region]['name']} / {province}"
            if region in self.regions
            else str(province)
        )

    def _not_modelled_text(self, a: dict[str, Any]) -> str:
        why = self.reasons[a["why"]] if 0 <= a["why"] < len(self.reasons) else "not modelled"
        return f"nearest known places are in {a['region']} ({a['province']}), {why}"

    def _forward_context(self, plon: float, plat: float, ids: list[str], prior: bool) -> dict:
        res = self.predict_one(plon, plat, ids, prior)
        r0 = res.iloc[0]
        fw = {
            "ptol_lon": plon,
            "ptol_lat": plat,
            "province": r0.province,
            "region_name": self.regions[r0.region]["name"] if r0.region in self.regions else None,
            "how": "automatic: majority of the 5 nearest known places in Ptolemy's frame",
            "not_modelled": None,
            "results": [],
        }
        if not bool(r0.modelled):
            why = self.assign(plat, plon).why.iloc[0]
            fw["not_modelled"] = self._not_modelled_text(
                {"region": r0.region, "province": r0.province, "why": int(why)}
            )
            return fw
        for r in res.to_dict("records"):
            near = self.nearest_known(r["pred_lat"], r["pred_lon"], 1)[0]
            fw["results"].append(
                {
                    "label": self.method_label(r["method"]),
                    "lat": r["pred_lat"],
                    "lon": r["pred_lon"],
                    **{k: r[k] for k in ("a_km", "b_km", "azimuth_deg", "q68", "q95")},
                    "nearest": {k: near[k] for k in ("name", "km", "pleiades")},
                }
            )
        return fw


def _isnan(x) -> bool:
    return isinstance(x, float) and math.isnan(x)


__all__ = ["EmpireCalculator", "haversine_km", "laea_forward", "laea_inverse", "parse_angle"]
