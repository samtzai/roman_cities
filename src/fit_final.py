"""
Stage ``fit_final``: the final model of the best method (``best.json``: lowest leave-one-out error).

The final map is the **jackknife mean** of the maps fitted in the leave-one-out folds of the
``cv`` stage (each one trained on all places but one; ``src/jackknife.py``). The per-city
uncertainty (inner out-of-fold errors) and, if the method uses it, the land/terrain prior are
fitted on all places.
Outputs in ``--output-dir``: ``model.json`` (loaded by ``src/inference.py``),
``metrics.json`` (the CV metrics of that method) and ``predictions.csv`` (in-sample, for
reference only).

    python3 -m src.fit_final --data outputs/data/places.csv --cv-dir outputs/cv \\
        --reports outputs/reports --output-dir outputs/final
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src import __version__
from src.jackknife import load_loo_maps, mean_map
from src.metrics import haversine_km
from src.model import build_model
from src.oof import oof_errors
from src.uncertainty import CityUncertainty
from src.utils.io import read_json, write_json
from src.utils.params import load_params


def fit_final(
    places: pd.DataFrame, best: dict, params: dict, loo_maps: list[dict] | None = None
) -> dict:
    variant = params["data_variants"][best["data"]]
    df = places
    if variant["subset"] == "original":
        df = df[df.is_original98.astype(bool)].reset_index(drop=True)
    spec = params["models"][best["model"]]
    seed = params["random_seed"]
    oof = oof_errors(df, lambda: build_model(spec), params["cv"]["inner_folds"], seed)
    model = mean_map(loo_maps) if loo_maps else build_model(spec).fit(df)
    unc = CityUncertainty(**params["uncertainty"]).fit(df, oof)
    card = {
        "name": "roman_cities_final",
        "version": __version__,
        "cell": best,
        "trained_on": len(df),
        "jackknife_maps": len(loo_maps or []),
        "rule": (
            "best method (lowest leave-one-out error); "
            "map = mean of the leave-one-out maps (see best.json)"
        ),
        "model": model.to_dict(),
        "uncertainty": unc.to_dict(),
        "prior": None,
    }
    if best["post"] == "prior":
        from src.site_prior import SitePrior, _terrain_features, load_geo

        pp, cache = params["post"]["prior"], params["geodata"]["cache_dir"]
        geo = load_geo(cache)
        pred = model.predict(df)
        prior = SitePrior(geo, lam=pp["lam"], radius_km=pp["radius_km"], step_km=pp["step_km"])
        prior.fit(df.Modern_Lat, df.Modern_Lon, pred[:, 0], pred[:, 1])
        feats = _terrain_features(geo, df.Modern_Lat.to_numpy(), df.Modern_Lon.to_numpy())
        card["prior"] = {
            **pp,
            "cache_dir": cache,
            "sigma_km": prior.sigma_km,
            "city_features": feats.tolist(),
        }
    return card


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--cv-dir", default="outputs/cv")
    parser.add_argument("--reports", default="outputs/reports")
    parser.add_argument("--output-dir", default="outputs/final")
    args = parser.parse_args(argv)
    params = load_params()
    places = pd.read_csv(args.data)
    best = read_json(Path(args.reports) / "best.json")["best"]
    card = fit_final(places, best, params, load_loo_maps(args.cv_dir, best))
    out = Path(args.output_dir)
    write_json(card, out / "model.json")
    summary = pd.read_csv(Path(args.reports) / "summary.csv")
    m = summary[summary.eval_set == "E98"]
    for k, v in best.items():
        m = m[m[k] == v]
    cols = ["split", "mae_km", "median_km", "p90_km", "r2_lat", "r2_lon", "r2_km", "coverage_90"]
    write_json(
        {str(r["split"]): {c: float(r[c]) for c in cols[1:]} for _, r in m[cols].iterrows()},
        out / "metrics.json",
    )

    from src.inference import InferenceModel

    df = places
    pred = InferenceModel.from_folder(out).predict(df, apply_prior=card["prior"] is not None)
    pred.insert(
        0, "err_km", haversine_km(df.Modern_Lat, df.Modern_Lon, pred.pred_lat, pred.pred_lon)
    )
    pd.concat([df[["City", "Modern_Lat", "Modern_Lon"]], pred], axis=1).to_csv(
        out / "predictions.csv", index=False
    )
    print(f"final model: {best} trained on {card['trained_on']} places -> {out}")


if __name__ == "__main__":
    main()
