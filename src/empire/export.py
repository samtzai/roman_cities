"""
Stage ``empire_export``: the empire bundle of the online calculator and the Colab notebook.

For each method of ``empire.calculator.methods`` (cells of ``reports/best.json``: baseline,
reference, best) the final map is the **jackknife mean** of its leave-one-site-out maps, the
per-place radii are fitted on all places (inner out-of-fold errors) and the terrain prior of
every region on all its places. Outputs in ``--output-dir`` (default ``calculator/empire``):

* ``models.json`` - maps (empire / region / province), radii models with their reference places,
  the regions (centre, box, leave-one-site-out error), the known places (modelled and not
  modelled, for the region / province rule), the regions that are **not modelled** with the
  reason, and the raster description;
* ``prior_grids.bin`` - one ``uint8`` raster per region (0 = sea, 1..255 = quantised
  ``lam * log(p_city / p_land)`` of the region's terrain), concatenated; the description of
  each (offset, size, extent) is in ``models.json``;
* ``reference_predictions.json`` - Python predictions for every modelled place that the
  JavaScript version must reproduce (``tests/test_empire_calculator.py``).

The prior of the calculator is evaluated on those rasters (nearest cell) instead of the DEM; the
deviation from the exact ``RegionPrior`` is reported in ``--metrics``.

    python3 -m src.empire.export --data outputs/empire/data/places.csv \\
        --regions outputs/empire/data/regions.csv --cv-dir outputs/empire/cv \\
        --reports outputs/empire/reports --output-dir calculator/empire
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import __version__
from src.calculator import level_grid_quantiles
from src.empire.calculator import EmpireCalculator, haversine_km
from src.empire.model import EmpireAffine, average_models, build_model
from src.empire.projection import region_centres
from src.method_ellipse import region_ellipses
from src.oof import oof_errors
from src.uncertainty import CityUncertainty
from src.utils.io import read_json, write_json
from src.utils.params import load_params

LEVELS = ("0.8", "0.9")
WHY = ["outside the Roman Empire c. AD 150", "region with fewer than 40 identified places"]


def load_loo_maps(cv_dir: Path, model: str, centres: dict) -> list[dict[str, Any]]:
    """Maps fitted in the leave-one-site-out folds of ``model`` (with their centres)."""
    folds = json.loads((cv_dir / model / "maps.json").read_text())
    return [{**f, "centres": centres} for f in folds]


def fit_final(places: pd.DataFrame, cell: dict, params: dict, centres: dict, loo_maps: list):
    """Final map (jackknife mean) and radii model of one cell, fitted on all places."""
    cfg = params["empire"]
    spec = cfg["models"][cell["model"]]
    unc_cfg = {k: v for k, v in cfg["uncertainty"].items() if k != "inner_folds"}

    def make() -> EmpireAffine:
        return build_model(spec, centres)

    oof = oof_errors(places, make, cfg["uncertainty"]["inner_folds"], params["random_seed"])
    model = average_models(loo_maps) if loo_maps else make().fit(places)
    return model, CityUncertainty(**unc_cfg).fit(places, oof), oof


def method_record(
    mid: str, label: str, cell: dict, model: EmpireAffine, unc: CityUncertainty, metrics: dict
) -> dict[str, Any]:
    u, d = unc.to_dict(), model.to_dict()
    return {
        "id": mid,
        "label": label,
        "cell": cell,
        "kind": "empire_affine",
        "global": d["global"],
        "regions": d["regions"],
        "provinces": d["provinces"],
        "ref": f"ref_{mid}",
        "trained_on": len(u["ref_err"]),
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
        "prior": None,
        "loo_metrics": metrics,
    }


def region_raster(geo, prior, spec: dict) -> tuple[np.ndarray, dict[str, Any]]:
    """Terrain log-weight of one region on its lat/lon box: ``uint8`` raster + description."""
    from src.empire.prior import _terrain_features

    lon0, lat0, lon1, lat1 = geo.bbox
    step = float(spec["step_deg"])
    nrows, ncols = round((lat1 - lat0) / step), round((lon1 - lon0) / step)
    lat_c, lon_c = lat1 - (np.arange(nrows) + 0.5) * step, lon0 + (np.arange(ncols) + 0.5) * step
    lat_g, lon_g = (a.ravel() for a in np.meshgrid(lat_c, lon_c, indexing="ij"))
    land = np.zeros(len(lat_g), bool)
    for i in range(0, len(lat_g), 50000):
        sl = slice(i, i + 50000)
        land[sl] = geo.land.contains_km(geo.proj.forward(lat_g[sl], lon_g[sl]))
    t = np.full(len(lat_g), np.nan)
    li = np.where(land)[0]
    for i in range(0, len(li), 20000):
        j = li[i : i + 20000]
        f = _terrain_features(geo, lat_g[j], lon_g[j])
        t[j] = prior.lam * (np.log(prior.kde_city(f) + 1e-12) - np.log(prior.kde_land(f) + 1e-12))
    t_min, t_max = float(max(np.nanmin(t), spec["t_floor"])), float(np.nanmax(t))
    q = 1 + np.rint((np.clip(t, t_min, t_max) - t_min) / (t_max - t_min) * 254)
    grid = np.where(land, q, 0).astype(np.uint8)
    desc = {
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
    for r in places.itertuples():
        rec = {
            "name": r.City,
            "ptol_lat": float(r.Ptolemy_Lat),
            "ptol_lon": float(r.Ptolemy_Lon),
            "lat": round(float(r.Modern_Lat), 6),
            "lon": round(float(r.Modern_Lon), 6),
            "region": r.region_id,
            "province": r.province,
            "type": r.place_type,
            "gap": 0.0 if pd.isna(r.recension_gap_deg) else round(float(r.recension_gap_deg), 6),
            "low_conf": bool(r.confidence in ("probable", "uncertain")),
            "loo": {},
        }
        for mid, df in loo.items():
            row = df.loc[r.City]
            rec["loo"][mid] = [round(float(row.pred_lat), 6), round(float(row.pred_lon), 6)]
            rec["loo"][mid].append(round(float(row.err_km), 3))
        out.append(rec)
    return out


def loo_predictions(cv_dir: Path, cell: dict) -> pd.DataFrame:
    df = pd.read_csv(cv_dir / cell["model"] / "predictions.csv")
    return df[df.post == cell["post"]].set_index("City")


def export(
    places: pd.DataFrame,
    regions: pd.DataFrame,
    raw: pd.DataFrame,
    cv_dir: Path,
    reports: Path,
    params: dict,
    geo=None,
) -> tuple[dict, np.ndarray, dict, dict]:
    """Build ``models.json``, the rasters, the reference predictions and the metrics."""
    from src.empire.geo import EmpireGeo
    from src.empire.prior import RegionPrior

    cfg = params["empire"]
    ccfg = cfg["calculator"]
    best = read_json(reports / "best.json")
    summary = pd.read_csv(reports / "summary.csv")
    by_region = pd.read_csv(reports / "by_region.csv")
    centres = region_centres(places)
    regions = regions.set_index("region_id")
    pp = dict(cfg["post"]["prior"])
    min_places = pp.pop("min_places")
    geo = geo or EmpireGeo(cfg["geodata"]["cache_dir"], cfg["geodata"]["zoom"])

    cards, methods, loo, refs, models_ = {}, [], {}, {}, {}
    for mid in ccfg["methods"]:
        cell, label = best[mid], best[f"{mid}_label"]
        model, unc, _ = fit_final(
            places, cell, params, centres, load_loo_maps(cv_dir, cell["model"], centres)
        )
        m = summary[(summary.model == cell["model"]) & (summary.post == cell["post"])].iloc[0]
        cols = ["mae_km", "median_km", "p90_km", "r2_km", "coverage_80", "coverage_90"]
        rec = method_record(mid, label, cell, model, unc, {c: round(float(m[c]), 4) for c in cols})
        br = by_region[(by_region.model == cell["model"]) & (by_region.post == cell["post"])]
        rec["loo_by_region"] = {
            r.region_id: {"n": int(r.n), "mae_km": round(float(r.mae_km), 2)}
            for r in br.itertuples()
        }
        cards[mid], models_[mid] = unc, model
        methods.append(rec)
        ref = unc.ref_
        refs[rec["ref"]] = {
            "lat": ref.Ptolemy_Lat.round(6).tolist(),
            "lon": ref.Ptolemy_Lon.round(6).tolist(),
            "err": np.round(unc.ref_err_, 3).tolist(),
        }
        loo[mid] = loo_predictions(cv_dir, cell)
        rec["ellipse"] = {"regions": region_ellipses(loo[mid])}

    # terrain prior: one raster per region (shared by the methods), sigma per method and region
    rasters, descs, offset = [], {}, 0
    priors: dict[str, RegionPrior] = {}
    for r in regions.index:
        s = (places.region_id == r).to_numpy()
        if s.sum() < min_places:
            continue
        g = geo.region(r, regions.loc[r])
        pr = RegionPrior(g, **pp)
        pred = models_["best"].predict(places[s])
        pr.fit(places.Modern_Lat[s], places.Modern_Lon[s], pred[:, 0], pred[:, 1])
        grid, desc = region_raster(g, pr, ccfg["raster"])
        descs[r] = {**desc, "offset": offset}
        offset += grid.size
        rasters.append(grid)
        priors[r] = pr
    grid = np.concatenate(rasters)
    for rec in methods:
        if rec["cell"]["post"] != "prior":
            continue
        sigma = {}
        for r, pr in priors.items():
            s_ = (places.region_id == r).to_numpy()
            p = models_[rec["id"]].predict(places[s_])
            res = pr.geo.proj.forward(places.Modern_Lat[s_], places.Modern_Lon[s_])
            res = res - pr.geo.proj.forward(p[:, 0], p[:, 1])
            sigma[r] = float(np.sqrt((res**2).sum(axis=1).mean() / 2))
        rec["prior"] = {
            "lam": pp["lam"],
            "radius_km": pp["radius_km"],
            "step_km": pp["step_km"],
            "sigma_km": sigma,
        }

    # known places that are not modelled: only for the region / province rule
    modelled_ids = set(places.catalogue_id.astype(str))
    ex = raw[~raw.catalogue_id.astype(str).isin(modelled_ids)]
    why = np.where(ex.empire_status == "outside", 0, 1)
    not_modelled = [
        [round(float(a), 6), round(float(b), 6), c, d, int(w)]
        for a, b, c, d, w in zip(
            ex.Ptolemy_Lat, ex.Ptolemy_Lon, ex.region_id, ex.province, why, strict=True
        )
    ]
    excluded = (
        ex.assign(why=why)
        .groupby(["region_id", "region", "why"])
        .size()
        .reset_index(name="n")
        .sort_values(["region_id", "why"])
    )
    regs = []
    for r in regions.itertuples():
        regs.append(
            {
                "id": r.Index,
                "name": r.region,
                "centre": [float(r.lat0), float(r.lon0)],
                "bbox": [float(r.lon_min), float(r.lat_min), float(r.lon_max), float(r.lat_max)],
                "n_places": int(r.n_places),
                "n_provinces": int(r.n_provinces),
                "pct_confident": round(float(r.pct_confident), 1),
                "loo_mae_km": next(
                    (m["loo_by_region"][r.Index]["mae_km"] for m in methods if m["id"] == "best"),
                    None,
                ),
            }
        )
    prov_region = places.drop_duplicates("province").set_index("province").region_id.to_dict()
    models = {
        "name": "roman_cities_empire_calculator",
        "version": __version__,
        "frame": {"center": [15.0, 38.0], "lon_scale": float(np.cos(np.radians(40.0)))},
        "rule": {
            "k": int(ccfg["rule"]["k"]),
            "text": (
                "A point gets the region and province of the majority of its k nearest known "
                "places in Ptolemy's frame (longitude scaled by cos 40 deg); ties go to the "
                "closest. Known places of regions that are not modelled take part in the vote."
            ),
        },
        "reasons": WHY,
        "regions": regs,
        "excluded": excluded.assign(reason=[WHY[i] for i in excluded.why]).to_dict("records"),
        "province_region": prov_region,
        "methods": methods,
        "refs": refs,
        "places": places_table(places.reset_index(drop=True), loo),
        "not_modelled": not_modelled,
        "raster": {"file": "prior_grids.bin", "regions": descs},
    }
    calc = EmpireCalculator(models, grid)
    report = compare(places.reset_index(drop=True), calc, models_, priors, cards)
    return models, grid, report["reference"], report["metrics"]


def compare(places, calc: EmpireCalculator, models_, priors, uncs) -> dict:
    """Exact models (EmpireAffine, RegionPrior, CityUncertainty) vs the calculator arithmetic."""
    ref: dict[str, Any] = {"places": calc.places.name.tolist(), "methods": {}}
    metrics: dict[str, Any] = {"methods": {}}
    mirror = calc.predict(places_df(places), prior=False)
    mirror_p = calc.predict(places_df(places), prior=True)
    for mid, model in models_.items():
        exact = model.predict(places)
        mm = mirror[mirror.method == mid].reset_index(drop=True)
        dev = haversine_km(exact[:, 0], exact[:, 1], mm.pred_lat, mm.pred_lon)
        er = uncs[mid].predict(places)
        rad_dev = np.abs(er.radius_90.to_numpy() - mm.radius_90.to_numpy())
        rec = {
            "lat": mm.pred_lat.round(8).tolist(),
            "lon": mm.pred_lon.round(8).tolist(),
            "r80": mm.radius_80.round(6).tolist(),
            "r90": mm.radius_90.round(6).tolist(),
            "level": mm.confidence_level.tolist(),
        }
        stat = {
            "map_max_dev_km": float(dev.max()),
            "radius_90_max_dev_km": float(rad_dev.max()),
            "radius_90_places_dev_above_0.01_km": int((rad_dev > 0.01).sum()),
            "level_mismatch": int((er.confidence_level.to_numpy() != mm.confidence_level).sum()),
        }
        m = calc.methods[mid]
        if m["prior"]:
            rp = mirror_p[mirror_p.method == mid].reset_index(drop=True)
            full = np.zeros((len(places), 2))
            for r, pr in priors.items():
                s = (places.region_id == r).to_numpy()
                pr.sigma_km = m["prior"]["sigma_km"][r]
                lat, lon = pr.apply(exact[s, 0], exact[s, 1])
                full[s] = np.column_stack([lat, lon])
            d = haversine_km(full[:, 0], full[:, 1], rp.pred_lat, rp.pred_lon)
            true_err = haversine_km(places.Modern_Lat, places.Modern_Lon, full[:, 0], full[:, 1])
            rast_err = haversine_km(places.Modern_Lat, places.Modern_Lon, rp.pred_lat, rp.pred_lon)
            rec["lat_prior"] = rp.pred_lat.round(8).tolist()
            rec["lon_prior"] = rp.pred_lon.round(8).tolist()
            stat.update(
                prior_raster_vs_full_mean_km=float(d.mean()),
                prior_raster_vs_full_median_km=float(np.median(d)),
                prior_raster_vs_full_max_km=float(d.max()),
                prior_full_in_sample_mae_km=float(true_err.mean()),
                prior_raster_in_sample_mae_km=float(rast_err.mean()),
            )
        ref["methods"][mid] = rec
        metrics["methods"][mid] = stat
    a = calc.assign(
        places.Ptolemy_Lat.to_numpy(),
        places.Ptolemy_Lon.to_numpy(),
        exclude=np.arange(len(places)),
    )
    metrics["rule_loo_accuracy_region"] = float((a.region == places.region_id.to_numpy()).mean())
    metrics["rule_loo_accuracy_province"] = float((a.province == places.province.to_numpy()).mean())
    metrics["rule_loo_not_modelled"] = int((a.why >= 0).sum())
    return {"reference": ref, "metrics": metrics}


def places_df(places: pd.DataFrame) -> pd.DataFrame:
    """The inputs of the calculator for the known places (all the information the model has)."""
    return places[["Ptolemy_Lat", "Ptolemy_Lon", "region_id", "province"]].assign(
        recension_gap_deg=places.recension_gap_deg, confidence=places.confidence
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/empire/data/places.csv")
    parser.add_argument("--regions", default="outputs/empire/data/regions.csv")
    parser.add_argument("--cv-dir", default="outputs/empire/cv")
    parser.add_argument("--reports", default="outputs/empire/reports")
    parser.add_argument("--output-dir", default="calculator/empire")
    parser.add_argument("--metrics", default="outputs/empire/calculator/metrics.json")
    args = parser.parse_args(argv)
    params = load_params()
    places = pd.read_csv(args.data, dtype={"catalogue_id": str})
    raw = pd.read_csv(params["empire"]["dataset"], dtype={"catalogue_id": str})
    models, grid, reference, metrics = export(
        places, pd.read_csv(args.regions), raw, Path(args.cv_dir), Path(args.reports), params
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in (("models.json", models), ("reference_predictions.json", reference)):
        (out / name).write_text(json.dumps(obj, separators=(",", ":"), allow_nan=False) + "\n")
    (out / models["raster"]["file"]).write_bytes(grid.tobytes())
    size = {f: (out / f).stat().st_size for f in ("models.json", "prior_grids.bin")}
    metrics["bundle_bytes"] = size
    write_json(metrics, args.metrics)
    print(f"empire bundle -> {out} ({', '.join(m['id'] for m in models['methods'])}); {size}")


if __name__ == "__main__":
    main()
