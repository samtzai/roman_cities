"""
Stage ``export_calculator``: the fitted final maps of several methods as a small, static bundle
for the online calculator (``calculator/``) and the Colab notebook.

Methods (``calculator.methods`` in ``params.yaml``, cells of ``reports/best.json``): the baseline
linear map on the 98 cities, the simple reference and the best method. For each one the final
map is the jackknife mean of its leave-one-out maps and the per-city radii are fitted on all its
training places (``src.fit_final``). Outputs in ``--output-dir`` (default ``calculator``):

* ``models.json`` - maps (global and per province), uncertainty models with their reference
  places, the 241 known places (with leave-one-out positions) and the raster description;
* ``prior_grid.bin`` - the terrain prior as a ``uint8`` raster (0 = sea, 1..255 = quantised
  ``lam * log(p_city / p_land)``) so that the prior runs client-side;
* ``reference_predictions.json`` - Python predictions for the 241 places (map from the exact
  ``InferenceModel``, radii and prior from ``src.calculator``) that the JavaScript version must
  reproduce (``tests/test_calculator.py``).

The prior of the calculator is evaluated on that raster (nearest cell) instead of the full DEM;
its deviation from ``SitePrior`` is reported in ``--metrics``.

    python3 -m src.export_calculator --data outputs/data/places.csv --cv-dir outputs/cv \\
        --reports outputs/reports --output-dir calculator
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import __version__
from src.calculator import Calculator, haversine_km, level_grid_quantiles, to_km
from src.fit_final import fit_final
from src.inference import InferenceModel, build_prior
from src.jackknife import load_loo_maps
from src.method_ellipse import method_ellipse
from src.utils.io import read_json, write_json
from src.utils.params import load_params

LEVELS = ("0.8", "0.9")


def method_record(
    mid: str, label: str, cell: dict, card: dict, metrics: dict, ellipse: dict | None = None
) -> dict[str, Any]:
    """Serialisable record of one method from its ``fit_final`` card (+ its global ellipse)."""
    model, u = card["model"], card["uncertainty"]
    ref_key = f"ref_{mid}"
    return {
        "id": mid,
        "label": label,
        "cell": cell,
        "kind": model["kind"],
        "global": model["coef"] if model["kind"] == "linear" else model["global"],
        "provinces": {} if model["kind"] == "linear" else model["provinces"],
        "ref": ref_key,
        "trained_on": card["trained_on"],
        "uncertainty": {
            "features": u["features"],
            "adaptive": u["adaptive"],
            "k": u["k"],
            "clip": u["clip"],
            "mu": u["mu"],
            "sd": u["sd"],
            "beta": u["beta"],
            "intercept": u["intercept_"],
            "ref_scale": u["ref_scale"],
            "q": {k: u["q"][k] for k in LEVELS},
            "thresholds": u["thresholds"],
            "cal_q": level_grid_quantiles(u["cal_scores"]),
        },
        "prior": (
            None
            if card["prior"] is None
            else {k: card["prior"][k] for k in ("lam", "radius_km", "step_km", "sigma_km")}
        ),
        "loo_metrics": metrics,
        "ellipse": ellipse,
    }


def build_raster(card: dict, params: dict) -> tuple[np.ndarray, dict[str, Any]]:
    """Terrain prior on a lat/lon grid: ``uint8`` raster + description (see module doc)."""
    from src.site_prior import _terrain_features, load_geo

    spec = params["calculator"]["raster"]
    lon0, lat0, lon1, lat1 = spec["bbox"]
    step = float(spec["step_deg"])
    nrows, ncols = round((lat1 - lat0) / step), round((lon1 - lon0) / step)
    lat_c = lat1 - (np.arange(nrows) + 0.5) * step
    lon_c = lon0 + (np.arange(ncols) + 0.5) * step
    lat_g, lon_g = np.meshgrid(lat_c, lon_c, indexing="ij")
    geo = load_geo(params["geodata"]["cache_dir"])
    prior = build_prior(card, geo)
    lat_f, lon_f = lat_g.ravel(), lon_g.ravel()
    land = np.zeros(len(lat_f), bool)
    for i in range(0, len(lat_f), 50000):
        sl = slice(i, i + 50000)
        land[sl] = geo.land.contains_km(to_km(lat_f[sl], lon_f[sl]))
    t = np.full(len(lat_f), np.nan)
    li = np.where(land)[0]
    for i in range(0, len(li), 20000):
        j = li[i : i + 20000]
        f = _terrain_features(geo, lat_f[j], lon_f[j])
        t[j] = prior.lam * (np.log(prior.kde_city(f) + 1e-12) - np.log(prior.kde_land(f) + 1e-12))
    t_min, t_max = float(max(np.nanmin(t), spec["t_floor"])), float(np.nanmax(t))
    q = 1 + np.rint((np.clip(t, t_min, t_max) - t_min) / (t_max - t_min) * 254)
    grid = np.where(land, q, 0).astype(np.uint8).reshape(nrows, ncols)
    desc = {
        "file": "prior_grid.bin",
        "nrows": nrows,
        "ncols": ncols,
        "lat_max": lat1,
        "lon_min": lon0,
        "d_lat": step,
        "d_lon": step,
        "t_min": t_min,
        "t_max": t_max,
        "land_cells": int(land.sum()),
    }
    return grid, desc


def places_table(places: pd.DataFrame, loo: dict[str, pd.DataFrame]) -> list[dict[str, Any]]:
    out = []
    for _, r in places.reset_index(drop=True).iterrows():
        rec = {
            "name": r.City,
            "ptol_lat": float(r.Ptolemy_Lat),
            "ptol_lon": float(r.Ptolemy_Lon),
            "lat": round(float(r.Modern_Lat), 6),
            "lon": round(float(r.Modern_Lon), 6),
            "province": r.province,
            "type": r.place_type,
            "original": bool(r.is_original98),
            "gap": float(r.recension_gap_deg),
            "low_conf": bool(r.confidence in ("probable", "uncertain")),
            "loo": {},
        }
        for mid, df in loo.items():
            row = df.loc[r.City]
            if not np.isnan(row.pred_lat):
                rec["loo"][mid] = [
                    round(float(row.pred_lat), 6),
                    round(float(row.pred_lon), 6),
                    round(float(row.err_km), 3),
                ]
        out.append(rec)
    return out


def loo_predictions(cv_dir: Path, cell: dict) -> pd.DataFrame:
    df = pd.read_csv(cv_dir / "loo" / cell["data"] / cell["model"] / "predictions.csv")
    df = df[(df.post == cell["post"]) & (df.split == "loo")]
    return df.groupby("City").first()


def export(
    places: pd.DataFrame, cv_dir: Path, reports: Path, params: dict
) -> tuple[dict, np.ndarray, dict, dict]:
    """Build ``models.json``, the raster, the reference predictions and the metrics."""
    best = read_json(reports / "best.json")
    summary = pd.read_csv(reports / "summary.csv")
    ids = params["calculator"]["methods"]
    cards, methods, loo, refs = {}, [], {}, {}
    for mid in ids:
        cell, label = best[mid], best[f"{mid}_label"]
        card = fit_final(places, cell, params, load_loo_maps(cv_dir, cell))
        cards[mid] = card
        m = summary[(summary.eval_set == "E98") & (summary.split == "loo")]
        for k, v in cell.items():
            m = m[m[k] == v]
        cols = ["mae_km", "median_km", "p90_km", "r2_km", "coverage_80", "coverage_90"]
        metrics = {c: round(float(m.iloc[0][c]), 4) for c in cols if c in m}
        loo[mid] = loo_predictions(cv_dir, cell)
        train = loo[mid].is_original98.astype(bool) if cell["data"] == "d0_98" else None
        ell = method_ellipse(loo[mid], train)
        methods.append(method_record(mid, label, cell, card, metrics, ell))
        ref = card["uncertainty"]["ref"]
        refs[methods[-1]["ref"]] = {
            "lat": ref["Ptolemy_Lat"],
            "lon": ref["Ptolemy_Lon"],
            "err": card["uncertainty"]["ref_err"],
        }
    prior_id = next((m["id"] for m in methods if m["prior"]), None)
    grid, raster = build_raster(cards[prior_id], params) if prior_id else (None, None)
    places = places.reset_index(drop=True)
    models = {
        "name": "roman_cities_calculator",
        "version": __version__,
        "frame": {"center": [40.0, 10.0], "lon_scale": float(np.cos(np.radians(40.0)))},
        "province_rule": {
            "k": int(params["calculator"]["province_rule"]["k"]),
            "text": (
                "A point gets the province of the majority of its k nearest known places in "
                "Ptolemy's frame (longitude scaled by cos 40 deg); ties go to the closest."
            ),
        },
        "methods": methods,
        "refs": refs,
        "places": places_table(places, loo),
        "raster": raster,
    }
    calc = Calculator(models, grid)
    report = compare(places, cards, calc)
    return models, grid, report["reference"], report["metrics"]


def compare(places: pd.DataFrame, cards: dict[str, dict], calc: Calculator) -> dict:
    """Exact ``InferenceModel`` vs the calculator arithmetic on the 241 places."""
    names = [p["name"] for p in calc.models["places"]]
    ref: dict[str, Any] = {"places": names, "methods": {}}
    metrics: dict[str, Any] = {"methods": {}}
    mirror = calc.predict(places, prior=False)
    mirror_p = calc.predict(places, prior=True)
    for mid, card in cards.items():
        inf = InferenceModel(card)
        exact = inf.predict(places, apply_prior=False)
        mm = mirror[mirror.method == mid].reset_index(drop=True)
        dev = haversine_km(exact.pred_lat, exact.pred_lon, mm.pred_lat, mm.pred_lon)
        rad_dev = np.abs(exact.radius_90.to_numpy() - mm.radius_90.to_numpy())
        rec = {
            "lat": exact.pred_lat.round(8).tolist(),
            "lon": exact.pred_lon.round(8).tolist(),
            "r80": mm.radius_80.round(6).tolist(),
            "r90": mm.radius_90.round(6).tolist(),
            "level": mm.confidence_level.tolist(),
        }
        # radii: the exact model takes the k nearest places with cKDTree, whose choice among
        # equidistant places (Ptolemy's grid has many ties) is arbitrary; the calculator takes the
        # lowest index. Only those places differ.
        stat = {
            "map_max_dev_km": float(dev.max()),
            "radius_90_max_dev_km": float(rad_dev.max()),
            "radius_90_places_dev_above_0.01_km": int((rad_dev > 0.01).sum()),
            "level_mismatch": int((exact.confidence_level.to_numpy() != mm.confidence_level).sum()),
        }
        if card["prior"]:
            full = inf.predict(places, apply_prior=True)
            rp = mirror_p[mirror_p.method == mid].reset_index(drop=True)
            rec["lat_prior"] = rp.pred_lat.round(8).tolist()
            rec["lon_prior"] = rp.pred_lon.round(8).tolist()
            d = haversine_km(full.pred_lat, full.pred_lon, rp.pred_lat, rp.pred_lon)
            true_err = haversine_km(
                places.Modern_Lat, places.Modern_Lon, full.pred_lat, full.pred_lon
            )
            rast_err = haversine_km(places.Modern_Lat, places.Modern_Lon, rp.pred_lat, rp.pred_lon)
            stat.update(
                prior_raster_vs_full_mean_km=float(d.mean()),
                prior_raster_vs_full_max_km=float(d.max()),
                prior_full_in_sample_mae_km=float(true_err.mean()),
                prior_raster_in_sample_mae_km=float(rast_err.mean()),
            )
        ref["methods"][mid] = rec
        metrics["methods"][mid] = stat
    prov = calc.assign_province(
        places.Ptolemy_Lat, places.Ptolemy_Lon, exclude=np.arange(len(places))
    )
    metrics["province_rule_loo_accuracy"] = float((prov == places.province.to_numpy()).mean())
    return {"reference": ref, "metrics": metrics}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--cv-dir", default="outputs/cv")
    parser.add_argument("--reports", default="outputs/reports")
    parser.add_argument("--output-dir", default="calculator")
    parser.add_argument("--metrics", default="outputs/calculator/metrics.json")
    args = parser.parse_args(argv)
    params = load_params()
    places = pd.read_csv(args.data)
    models, grid, reference, metrics = export(places, Path(args.cv_dir), Path(args.reports), params)
    out = Path(args.output_dir)
    write_json(models, out / "models.json")
    write_json(reference, out / "reference_predictions.json")
    if grid is not None:
        (out / models["raster"]["file"]).write_bytes(grid.tobytes())
    write_json(metrics, args.metrics)
    print(f"calculator bundle -> {out} ({', '.join(m['id'] for m in models['methods'])})")


if __name__ == "__main__":
    main()
