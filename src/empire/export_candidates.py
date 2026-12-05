"""
Stage ``empire_export_candidates``: the search space of the candidate finder in empire mode.

Every point entry of Ptolemy's catalogue in a **modelled** province (13 regions, 45 provinces;
``data/ptolemy_catalogue_points.csv``, identified or not, islands left out as in the model) is
converted with each method of the empire bundle (map of its region / province = catalogue
chapter, regional terrain prior on the browser rasters), and its radius scale is stored
(``calculator/empire/candidates.json``). The bundle also lists the identified places of the regions
that are **not** modelled, with their modern coordinates, so that the modern-frame rule of the
literal inverse can say *not modelled* instead of forcing a wrong region.

Validation as for Hispania (``src.export_candidates``): rank of the true entry of each of the
2,187 known places at its real site, with its leave-one-site-out position and other listings of the
same site removed; overall and per region.

    python3 -m src.empire.export_candidates --catalogue data/ptolemy_catalogue_points.csv \\
        --data outputs/empire/data/places.csv --bundle calculator/empire
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.candidates import CandidateCatalogue
from src.empire.calculator import EmpireCalculator
from src.export_candidates import bundle, finish, validate
from src.utils.params import load_params


def empire_pool(cat: pd.DataFrame, places: pd.DataFrame, calc: EmpireCalculator, spec: dict):
    """Catalogue entries of the modelled provinces (known places matched by catalogue id)."""
    prov_region = calc.models["province_region"]
    c = cat[cat.province.map(prov_region).isin(list(calc.regions))]
    c = c[~c.feature_type.isin(spec["exclude_types"])].reset_index(drop=True)
    by_id = {cid: i for i, cid in enumerate(places.catalogue_id)}
    known = np.array([by_id.get(x, -1) for x in c.catalogue_id])
    return pd.DataFrame(
        {
            "catalogue_id": c.catalogue_id,
            "name": c.name,
            "ptol_lon": c.Ptolemy_Lon,
            "ptol_lat": c.Ptolemy_Lat,
            "recension": c.ptolemy_edition,
            "province": c.province,
            "region": c.province.map(prov_region),
            "feature_type": c.feature_type,
            "known": known,
            "identified": c.identified.astype(bool),
            "identification": c.identification.fillna(""),
            "ident_lat": c.Modern_Lat,
            "ident_lon": c.Modern_Lon,
            "pleiades": c.pleiades_id.fillna("").astype(str),
            "ident_confidence": c.identification_confidence.fillna(""),
            "gap": c.recension_gap_deg,
        }
    )


def outside_places(oik: pd.DataFrame, places: pd.DataFrame, viability: dict) -> list[list]:
    """Identified places that are not modelled: ``[lat, lon, region, province, why]``."""
    rest = oik[~oik.catalogue_id.isin(set(places.catalogue_id))]
    why = np.where(rest.empire_status.isin(viability["empire_status"]), 1, 0)
    return [
        [
            round(float(r.Modern_Lat), 5),
            round(float(r.Modern_Lon), 5),
            r.region_id,
            r.province,
            int(w),
        ]
        for r, w in zip(rest.itertuples(), why, strict=True)
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--catalogue", default="data/ptolemy_catalogue_points.csv")
    parser.add_argument("--data", default="outputs/empire/data/places.csv")
    parser.add_argument("--bundle", default="calculator/empire")
    parser.add_argument("--metrics", default="outputs/empire/calculator/candidates/metrics.json")
    parser.add_argument("--ranks", default="outputs/empire/calculator/candidates/ranks.csv")
    args = parser.parse_args(argv)
    params = load_params()
    cfg = params["empire"]
    spec = cfg["candidates"]
    calc = EmpireCalculator.load(args.bundle)
    places = pd.read_csv(args.data)
    assert places.City.tolist() == calc.places.name.tolist(), "places.csv != models.json places"
    cat = pd.read_csv(args.catalogue, dtype={"pleiades_id": str})
    pool = empire_pool(cat, places, calc, spec)
    df = pd.DataFrame(
        {
            "Ptolemy_Lat": pool.ptol_lat,
            "Ptolemy_Lon": pool.ptol_lon,
            "region_id": pool.region,
            "province": pool.province,
            "recension_gap_deg": pool.gap,
        }
    )
    long = calc.predict(df, prior=True)
    assert long.modelled.all()
    preds = {mid: long[long.method == mid].reset_index(drop=True) for mid in calc.methods}
    data = bundle(pool, preds, calc.methods, "empire", spec["site_km"], spec["rule_modern"]["k"])
    data["outside"] = outside_places(pd.read_csv(cfg["dataset"]), places, cfg["viability"])
    calc._catalogue = CandidateCatalogue(data)
    metrics, ranks = validate(
        calc._catalogue,
        calc.methods,
        calc.models["places"],
        spec["validation"]["top"],
        region_of=lambda p: calc.regions[p["region"]]["name"],
    )
    metrics = finish(calc, data, metrics, pool, args)
    Path(args.ranks).parent.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(args.ranks, index=False)
    best = metrics["methods"]["best"]["sites"]
    print(
        f"empire candidates -> {args.bundle}/candidates.json ({len(pool)} entries); best: rank-1 "
        f"{best['top1']:.1%}, top-5 {best['top5']:.1%}, top-10 {best['top10']:.1%}"
    )


if __name__ == "__main__":
    main()
