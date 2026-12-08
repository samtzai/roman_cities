"""
Ptolemy -> modern coordinates calculator (runtime, no pipeline dependencies).

The exported models of the ``export_calculator`` stage (``calculator/models.json`` and
``calculator/prior_grid.bin``) are everything needed to convert Ptolemy's coordinates, in Python
(this module, e.g. in the Colab notebook) or in the browser (``calculator/calc.js`` implements the
very same arithmetic; ``tests/test_calculator.py`` checks both against each other).

    from src.calculator import Calculator
    calc = Calculator.load()                       # all methods
    calc.predict_one(7.5, 40.0, ["baseline", "best"])

For every method the output has the corrected position, the 80 / 90 % radii (km) and the
confidence level. Methods with a terrain prior apply it on the precomputed raster
(``prior_grid.bin``), which is an approximation of ``src.site_prior.SitePrior``.

This module only needs numpy and pandas and imports nothing from the rest of the package, so it
also works from the installed wheel (``roman_cities.calculator``).
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import grid as grid_lib
from .candidates import CandidateTools
from .method_ellipse import ellipse_columns

CENTER = np.array([40.0, 10.0])  # (lat, lon) centring of Ptolemy's coordinates
LON_SCALE = math.cos(math.radians(40.0))  # Ptolemy frame metric used for neighbours
LEVEL_NAMES = ("alta", "media", "baja")


# ----------------------------------------------------------------------------- angles
_FRACTIONS = {
    "½": "1/2",
    "⅓": "1/3",
    "⅔": "2/3",
    "¼": "1/4",
    "¾": "3/4",
    "⅙": "1/6",
    "⅚": "5/6",
    "⅛": "1/8",
    "⅜": "3/8",
    "⅝": "5/8",
    "⅞": "7/8",
}
_NUM = r"\d+(?:\.\d+)?"


def parse_angle(text: str) -> float:
    """
    Degrees from the notations used for Ptolemy's coordinates.

    ``7.5``, ``7,5``, ``7½``, ``7 1/2``, ``36 2/3``, ``7 30'``, ``7°30'``, ``7° 30′ 36″``,
    ``7:30``, ``7;30``, ``7d30m`` and ``7 30`` (degrees and minutes); a leading ``-`` negates.
    Raises ``ValueError`` for anything else.
    """
    s = str(text).strip().replace("−", "-").replace("⁄", "/")
    if not s:
        raise ValueError("empty angle")
    sign = -1.0 if s[0] == "-" else 1.0
    if s[0] in "+-":
        s = s[1:].strip()
    for ch, frac in _FRACTIONS.items():
        s = s.replace(ch, " " + frac + " ")
    s = s.replace("′", "'").replace("’", "'").replace("″", '"').replace("”", '"')
    s = s.replace("º", "°").replace("˚", "°").replace(",", ".")
    s = re.sub(r"\s+", " ", s).strip()
    if not s or not re.fullmatch(r"[\d\s.'\"°:;+/dmsegin]*", s, re.IGNORECASE):
        raise ValueError(f"cannot read the angle {text!r}")
    if "/" in s:  # integer / fraction sum, e.g. "7 1/2" or "36 2/3 1/12"
        total = 0.0
        for tok in [t for t in re.split(r"[\s+]+", s) if t]:
            if re.fullmatch(_NUM, tok):
                total += float(tok)
            elif re.fullmatch(r"\d+/\d+", tok):
                a, b = tok.split("/")
                if int(b) == 0:
                    raise ValueError(f"cannot read the angle {text!r}")
                total += int(a) / int(b)
            else:
                raise ValueError(f"cannot read the angle {text!r}")
        return sign * total
    if re.fullmatch(_NUM, s) or re.fullmatch(r"\.\d+", s):
        return sign * float(s)
    nums = re.findall(_NUM, s)
    if not 1 <= len(nums) <= 3 or re.search(r"\d\.(?!\d)", s):
        raise ValueError(f"cannot read the angle {text!r}")
    rest = re.sub(_NUM, "", s)
    if not re.fullmatch(r"[\s'\"°:;dmsegin]*", rest, re.IGNORECASE):
        raise ValueError(f"cannot read the angle {text!r}")
    if len(nums) > 1 and float(nums[1]) >= 60 or len(nums) > 2 and float(nums[2]) >= 60:
        raise ValueError(f"minutes and seconds must be below 60 in {text!r}")
    value = float(nums[0])
    if len(nums) > 1:
        value += float(nums[1]) / 60.0
    if len(nums) > 2:
        value += float(nums[2]) / 3600.0
    return sign * value


# ----------------------------------------------------------------------------- UTM 30N
# ETRS89 / UTM zone 30N (EPSG:25830), Krueger series (same as PROJ's ``etmerc``); the site prior
# works in these km, and calc.js implements the same series.
_A, _F = 6378137.0, 1 / 298.257222101  # GRS80
_K0, _LON0, _E0 = 0.9996, math.radians(-3.0), 500000.0
_N = _F / (2 - _F)
_AA = _A / (1 + _N) * (1 + _N**2 / 4 + _N**4 / 64 + _N**6 / 256)
_ALPHA = (
    _N / 2 - 2 * _N**2 / 3 + 5 * _N**3 / 16 + 41 * _N**4 / 180 - 127 * _N**5 / 288,
    13 * _N**2 / 48 - 3 * _N**3 / 5 + 557 * _N**4 / 1440 + 281 * _N**5 / 630,
    61 * _N**3 / 240 - 103 * _N**4 / 140 + 15061 * _N**5 / 26880,
    49561 * _N**4 / 161280 - 179 * _N**5 / 168,
    34729 * _N**5 / 80640,
)
_BETA = (
    _N / 2 - 2 * _N**2 / 3 + 37 * _N**3 / 96 - _N**4 / 360 - 81 * _N**5 / 512,
    _N**2 / 48 + _N**3 / 15 - 437 * _N**4 / 1440 + 46 * _N**5 / 105,
    17 * _N**3 / 480 - 37 * _N**4 / 840 - 209 * _N**5 / 4480,
    4397 * _N**4 / 161280 - 11 * _N**5 / 504,
    4583 * _N**5 / 161280,
)
_DELTA = (
    2 * _N - 2 * _N**2 / 3 - 2 * _N**3 + 116 * _N**4 / 45 + 26 * _N**5 / 45,
    7 * _N**2 / 3 - 8 * _N**3 / 5 - 227 * _N**4 / 45 + 2704 * _N**5 / 315,
    56 * _N**3 / 15 - 136 * _N**4 / 35 - 1262 * _N**5 / 105,
    4279 * _N**4 / 630 - 332 * _N**5 / 35,
    4174 * _N**5 / 315,
)


def to_km(lat, lon) -> np.ndarray:
    """(lat, lon) degrees -> (n, 2) ETRS89 / UTM 30N (easting, northing) in km."""
    phi = np.radians(np.asarray(lat, float))
    lam = np.radians(np.asarray(lon, float)) - _LON0
    c = 2 * math.sqrt(_N) / (1 + _N)
    sp = np.sin(phi)
    t = np.sinh(np.arctanh(sp) - c * np.arctanh(c * sp))
    xi0 = np.arctan2(t, np.cos(lam))
    eta0 = np.arctanh(np.sin(lam) / np.sqrt(1 + t * t))
    xi, eta = xi0.copy(), eta0.copy()
    for j, a in enumerate(_ALPHA, 1):
        xi = xi + a * np.sin(2 * j * xi0) * np.cosh(2 * j * eta0)
        eta = eta + a * np.cos(2 * j * xi0) * np.sinh(2 * j * eta0)
    return np.column_stack([_E0 + _K0 * _AA * eta, _K0 * _AA * xi]) / 1000.0


def from_km(xy) -> tuple[np.ndarray, np.ndarray]:
    """(n, 2) UTM 30N km -> (lat, lon) degrees."""
    xy = np.asarray(xy, float)
    xi = xy[:, 1] * 1000.0 / (_K0 * _AA)
    eta = (xy[:, 0] * 1000.0 - _E0) / (_K0 * _AA)
    xi1, eta1 = xi.copy(), eta.copy()
    for j, b in enumerate(_BETA, 1):
        xi1 = xi1 - b * np.sin(2 * j * xi) * np.cosh(2 * j * eta)
        eta1 = eta1 - b * np.cos(2 * j * xi) * np.sinh(2 * j * eta)
    chi = np.arcsin(np.sin(xi1) / np.cosh(eta1))
    phi = chi.copy()
    for j, d in enumerate(_DELTA, 1):
        phi = phi + d * np.sin(2 * j * chi)
    lam = _LON0 + np.arctan2(np.sinh(eta1), np.cos(xi1))
    return np.degrees(phi), np.degrees(lam)


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance (km, sphere of 6371 km)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(lon2) - np.radians(lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))


# ----------------------------------------------------------------------------- confidence levels
def level_grid_quantiles(cal_scores) -> list[float]:
    """
    Split-conformal quantiles of normalised calibration scores at the levels 1 %, 2 %, ..., 99 %
    (``cal_q`` of the bundles; same formula as ``src.uncertainty.conformal_quantile``, so the
    80 % and 90 % entries equal ``q``). The candidate finder reads from them the smallest
    confidence level whose circle contains a site.
    """
    cal = np.sort(np.asarray(cal_scores, float))
    n = len(cal)
    return [
        float(np.quantile(cal, min(1.0, np.ceil((n + 1) * k / 100.0) / n))) for k in range(1, 100)
    ]


# ----------------------------------------------------------------------------- calculator
def _ptolemy_xy(lat, lon) -> np.ndarray:
    return np.column_stack([np.asarray(lat, float), np.asarray(lon, float) * LON_SCALE])


def _knn(xy: np.ndarray, ref_xy: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """``k`` nearest reference points (stable order for ties): distances and indices."""
    d = np.sqrt(((xy[:, None, :] - ref_xy[None, :, :]) ** 2).sum(axis=2))
    idx = np.argsort(d, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(d, idx, axis=1), idx


class Calculator(CandidateTools):
    """
    Loads ``models.json`` + ``prior_grid.bin`` and converts Ptolemy coordinates; the candidate
    finder, the literal inverse and the LLM prompt come from ``CandidateTools``
    (``src/candidates.py``, reads ``candidates.json``).
    """

    def __init__(self, models: dict[str, Any], grid: np.ndarray | None = None) -> None:
        self.models = models
        self.methods = {m["id"]: m for m in models["methods"]}
        self.places = pd.DataFrame(models["places"])
        self.rule_k = int(models["province_rule"]["k"])
        self._pl_xy = _ptolemy_xy(self.places.ptol_lat, self.places.ptol_lon)
        self._pl_prov = self.places.province.to_numpy()
        self.refs = {
            k: {
                "xy": _ptolemy_xy(v["lat"], v["lon"]),
                "err": np.asarray(v["err"], float),
            }
            for k, v in models["refs"].items()
        }
        self.grid = grid
        r = models["raster"]
        self.raster = r

    # -- loading
    @classmethod
    def default_dir(cls) -> Path:
        """``calculator/`` of the repository, or the data folder of the installed wheel."""
        here = Path(__file__).resolve().parent
        for cand in (here.parent / "calculator", here / "data"):
            if (cand / "models.json").exists():
                return cand
        raise FileNotFoundError(
            "calculator/models.json not found; run `dvc repro export_calculator`"
        )

    @classmethod
    def load(cls, folder: str | Path | None = None) -> Calculator:
        folder = Path(folder) if folder else cls.default_dir()
        models = json.loads((folder / "models.json").read_text(encoding="utf-8"))
        r = models["raster"]
        raw = np.frombuffer((folder / r["file"]).read_bytes(), np.uint8)
        calc = cls(models, raw.reshape(r["nrows"], r["ncols"]))
        calc.folder = folder
        return calc

    # -- provinces
    def assign_province(self, lat, lon, exclude=None) -> np.ndarray:
        """
        Province of points by Ptolemy's coordinates: majority vote of the ``k`` nearest known
        places (ties: the province of the closest of the tied ones). ``exclude`` gives, per
        point, the index in ``models["places"]`` of a known place to leave out (the place the
        point itself is, for the leave-one-out accuracy of the rule).
        """
        xy = _ptolemy_xy(np.atleast_1d(lat), np.atleast_1d(lon))
        d = np.sqrt(((xy[:, None, :] - self._pl_xy[None, :, :]) ** 2).sum(axis=2))
        if exclude is not None:
            d[np.arange(len(xy)), np.asarray(exclude)] = np.inf
        idx = np.argsort(d, axis=1, kind="stable")[:, : self.rule_k]
        out = []
        for row in idx:
            votes: dict[str, int] = {}
            for i in row:
                votes[self._pl_prov[i]] = votes.get(self._pl_prov[i], 0) + 1
            top = max(votes.values())
            out.append(next(self._pl_prov[i] for i in row if votes[self._pl_prov[i]] == top))
        return np.array(out)

    # -- model
    def _map(self, m: dict[str, Any], lat, lon, province) -> np.ndarray:
        x = np.column_stack(
            [np.ones(len(lat)), np.asarray(lat) - CENTER[0], np.asarray(lon) - CENTER[1]]
        )
        glob = np.asarray(m["global"], float)
        out = x @ glob
        for p, coef in m["provinces"].items():
            s = province == p
            if s.any():
                out[s] = x[s] @ np.asarray(coef, float)
        return out

    # -- Ptolemy's graticule on the modern map
    def _is_land(self, lat, lon) -> np.ndarray:
        """Land cells of the terrain-prior raster (``True`` everywhere if there is no raster)."""
        r, lat, lon = self.raster, np.asarray(lat, float), np.asarray(lon, float)
        if self.grid is None:
            return np.ones(lat.shape, bool)
        with np.errstate(invalid="ignore"):
            row = np.floor((r["lat_max"] - lat) / r["d_lat"])
            col = np.floor((lon - r["lon_min"]) / r["d_lon"])
        ok = (row >= 0) & (row < r["nrows"]) & (col >= 0) & (col < r["ncols"])
        out = np.zeros(lat.shape, bool)
        out[ok] = self.grid[row[ok].astype(int), col[ok].astype(int)] > 0
        return out

    def ptolemy_grid(
        self, method: str, step: float = 1.0, dense: float = grid_lib.DENSE_DEG
    ) -> list[dict[str, Any]]:
        """
        Ptolemy's meridians and parallels (every ``step`` degrees) as warped by ``method``:
        a list of ``{"kind": "lon" | "lat", "value", "province", "lat", "lon"}`` polylines in
        modern degrees, ``NaN`` where the line is outside the region of its map (see
        ``src/grid.py``). A single linear map has one entry per line; a per-province method one
        per province, kept inside the cell of that province (nearest known site, on land, inside
        the outline of the peninsula).
        """
        m = self.methods[method]
        provs = sorted(set(self._pl_prov)) if m["provinces"] else [None]
        sites = to_km(self.places.lat, self.places.lon)
        lines = grid_lib.graticule(
            grid_lib.degrees(*grid_lib.HISPANIA_LONS, step),
            grid_lib.degrees(*grid_lib.HISPANIA_LATS, step),
            grid_lib.HISPANIA_LON_SPAN,
            grid_lib.HISPANIA_LAT_SPAN,
            dense,
        )
        out = []
        for kind, value, plon, plat in lines:
            for prov in provs:
                pred = self._map(m, plat, plon, np.full(len(plat), prov, dtype=object))
                lat, lon = pred[:, 0], pred[:, 1]
                keep = self._is_land(lat, lon) & grid_lib.in_polygon(
                    lon, lat, grid_lib.IBERIA_LONLAT
                )
                if prov is not None:
                    xy = to_km(lat, lon)
                    near = np.argmin(((xy[:, None, :] - sites[None, :, :]) ** 2).sum(2), axis=1)
                    keep &= self._pl_prov[near] == prov
                if not keep.any():
                    continue
                out.append(
                    {
                        "kind": kind,
                        "value": value,
                        "province": prov or "all",
                        "lat": np.where(keep, lat, np.nan),
                        "lon": np.where(keep, lon, np.nan),
                    }
                )
        return out

    def _radii(self, m: dict[str, Any], lat, lon, gap, is_new, low_conf) -> pd.DataFrame:
        u = m["uncertainty"]
        ref = self.refs[m["ref"]]
        d, idx = _knn(_ptolemy_xy(lat, lon), ref["xy"], int(u["k"]))
        feats = {
            "log_gap": np.log1p(gap),
            "log_knn": np.log1p(d.mean(axis=1)),
            "log_nbr_err": np.log1p(ref["err"][idx].mean(axis=1)),
            "is_new": is_new,
            "low_conf": low_conf,
        }
        f = np.column_stack([feats[n] for n in u["features"]])
        z = (f - np.asarray(u["mu"])) / np.asarray(u["sd"])
        raw = np.exp(u["intercept"] + z @ np.asarray(u["beta"]))
        scale = np.clip(raw / u["ref_scale"], *u["clip"]) if u["adaptive"] else np.ones(len(f))
        r80, r90 = scale * u["q"]["0.8"], scale * u["q"]["0.9"]
        t1, t2 = u["thresholds"]
        level = np.where(r90 <= t1, "alta", np.where(r90 <= t2, "media", "baja"))
        return pd.DataFrame({"radius_80": r80, "radius_90": r90, "confidence_level": level})

    def _prior(self, m: dict[str, Any], lat, lon) -> tuple[np.ndarray, np.ndarray]:
        """Terrain prior on the precomputed raster (nearest cell; sea / outside = excluded)."""
        p, r, g = m["prior"], self.raster, self.grid
        off = np.arange(-p["radius_km"], p["radius_km"] + 1e-9, p["step_km"])
        gx, gy = np.meshgrid(off, off)
        cells = np.column_stack([gx.ravel(), gy.ravel()])
        cells = cells[np.hypot(cells[:, 0], cells[:, 1]) <= p["radius_km"]]
        t_lut = np.concatenate(
            [[np.nan], r["t_min"] + (np.arange(1, 256) - 1) / 254.0 * (r["t_max"] - r["t_min"])]
        )
        pts = to_km(lat, lon)
        out = pts.copy()
        for i, c in enumerate(pts):
            cand = c + cells
            la, lo = from_km(cand)
            row = np.floor((r["lat_max"] - la) / r["d_lat"]).astype(int)
            col = np.floor((lo - r["lon_min"]) / r["d_lon"]).astype(int)
            ok = (row >= 0) & (row < r["nrows"]) & (col >= 0) & (col < r["ncols"])
            t = np.full(len(cand), np.nan)
            t[ok] = t_lut[g[row[ok], col[ok]]]
            ok = ~np.isnan(t)
            if not ok.any():
                continue
            score = -(cells[ok] ** 2).sum(axis=1) / (2 * p["sigma_km"] ** 2) + t[ok]
            w = np.exp(score - score.max())
            out[i] = (cand[ok] * w[:, None]).sum(axis=0) / w.sum()
        return from_km(out)

    def predict(
        self,
        df: pd.DataFrame,
        methods: list[str] | None = None,
        prior: bool = True,
    ) -> pd.DataFrame:
        """
        Long table (one row per input row and method).

        ``df`` needs ``Ptolemy_Lat`` and ``Ptolemy_Lon``; optional columns: ``province`` (else
        assigned by the rule), ``recension_gap_deg``, ``is_original98``, ``confidence``
        (``probable`` / ``uncertain`` widen the radii). Without them a place is treated as a
        curated city. ``prior=False`` skips the terrain prior of the methods that have one.
        """
        lat, lon = df.Ptolemy_Lat.to_numpy(float), df.Ptolemy_Lon.to_numpy(float)
        if "province" in df and df.province.notna().all():
            prov = df.province.to_numpy()
        else:
            prov = self.assign_province(lat, lon)
        gap = (
            df.get("recension_gap_deg", pd.Series(0.0, index=df.index)).fillna(0.0).to_numpy(float)
        )
        is_new = (~df.get("is_original98", pd.Series(True, index=df.index)).astype(bool)).to_numpy(
            float
        )
        conf = df.get("confidence", pd.Series("curated", index=df.index))
        low = conf.isin(["probable", "uncertain"]).to_numpy(float)
        rows = []
        for mid in methods or list(self.methods):
            m = self.methods[mid]
            pred = self._map(m, lat, lon, prov)
            plat, plon = pred[:, 0], pred[:, 1]
            if prior and m.get("prior"):
                plat, plon = self._prior(m, plat, plon)
            res = self._radii(m, lat, lon, gap, is_new, low)
            res = pd.concat([res, ellipse_columns(m, n=len(df))], axis=1)
            res.insert(0, "pred_lon", plon)
            res.insert(0, "pred_lat", plat)
            res.insert(0, "province", prov)
            res.insert(0, "method", mid)
            res.insert(0, "row", np.arange(len(df)))
            rows.append(res)
        return pd.concat(rows, ignore_index=True)

    def predict_one(
        self, ptolemy_lon, ptolemy_lat, methods: list[str] | None = None, prior: bool = True
    ) -> pd.DataFrame:
        """One place; the coordinates are numbers or strings such as ``'7½'`` or ``"7 30'"``."""
        lon = ptolemy_lon if isinstance(ptolemy_lon, int | float) else parse_angle(ptolemy_lon)
        lat = ptolemy_lat if isinstance(ptolemy_lat, int | float) else parse_angle(ptolemy_lat)
        df = pd.DataFrame({"Ptolemy_Lat": [float(lat)], "Ptolemy_Lon": [float(lon)]})
        return self.predict(df, methods, prior).drop(columns="row")

    def convert_table(
        self,
        table: pd.DataFrame,
        lon_col: str = "ptolemy_lon",
        lat_col: str = "ptolemy_lat",
        methods: list[str] | None = None,
        prior: bool = True,
    ) -> pd.DataFrame:
        """
        Batch conversion of a table with Ptolemy's longitude and latitude (numbers or strings in
        any notation of ``parse_angle``). Returns the table plus, per method, the columns
        ``<id>_lat``, ``<id>_lon``, ``<id>_r80``, ``<id>_r90`` and ``<id>_level``, and the
        province used. Rows that cannot be read get NaN and the reason in ``error``.
        """
        out = table.copy()
        lon, lat, err = [], [], []
        for a, b in zip(table[lon_col], table[lat_col], strict=True):
            try:
                lon.append(a if isinstance(a, int | float) else parse_angle(a))
                lat.append(b if isinstance(b, int | float) else parse_angle(b))
                err.append("")
            except ValueError as e:
                lon.append(np.nan)
                lat.append(np.nan)
                err.append(str(e))
        ok = ~np.isnan(lon) & ~np.isnan(lat)
        out["error"] = err
        ids = methods or list(self.methods)
        if ok.any():
            df = pd.DataFrame(
                {"Ptolemy_Lat": np.asarray(lat)[ok], "Ptolemy_Lon": np.asarray(lon)[ok]}
            )
            long = self.predict(df, ids, prior)
            out["province"] = None
            out.loc[ok, "province"] = long[long.method == ids[0]].province.to_numpy()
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
