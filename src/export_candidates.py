"""
Stage ``export_candidates``: the search space of the candidate finder for Roman Hispania.

Every point entry of Ptolemy's catalogue in Baetica, Lusitania and Tarraconensis that has
coordinates (``data/ptolemy_catalogue_points.csv``: identified or not; islands left out as in the
model) is converted with each method of the calculator bundle (map + terrain prior on the
browser raster, known province = catalogue chapter), and its radius scale is stored, so that the
page ranks candidates for a modern site without converting the whole catalogue
(``calculator/candidates.json``, read by ``src.candidates`` and ``calc.js``).

The 241 known places keep the coordinates the model uses (the curated Müller values for the 98
cities). A candidate's radius assumes its identification would be right (``low_conf`` = 0).

**Validation** (leave-one-out style): for each known place, the finder is run at its real site
with the entry's position replaced by its leave-one-out estimate (the map fitted without it) and
other listings of the same site (identified entries within ``site_km``) removed; the rank of the
true entry gives rank-1 / top-5 / top-10 rates (``--metrics``, per place in ``--ranks``).

    python3 -m src.export_candidates --catalogue data/ptolemy_catalogue_points.csv \\
        --data outputs/data/places.csv --bundle calculator
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src import __version__
from src.calculator import Calculator, haversine_km
from src.candidates import SITE_TYPES, CandidateCatalogue, smallest_level
from src.utils.io import write_json
from src.utils.params import load_params

RULE_TEXT = (
    "A modern point gets the province (and region) of the majority of its k nearest known places "
    "by great-circle distance; ties go to the closest."
)


def write_compact(obj: Any, path: Path) -> None:
    """JSON without indentation (the bundle is downloaded by the page)."""
    path.write_text(
        json.dumps(obj, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def site_groups(lat: np.ndarray, lon: np.ndarray, site_km: float) -> np.ndarray:
    """Single-linkage groups of identified entries closer than ``site_km`` (-1 = unidentified)."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    out = np.full(len(lat), -1)
    ok = np.where(~np.isnan(lat))[0]
    r = 6371.0088
    xy = r * np.column_stack(
        [np.radians(lon[ok]) * np.cos(np.radians(lat[ok])), np.radians(lat[ok])]
    )
    pairs = cKDTree(xy).query_pairs(site_km, output_type="ndarray")
    n = len(ok)
    adj = np.zeros((n, n), bool)
    if len(pairs):
        adj[pairs[:, 0], pairs[:, 1]] = True
    _, lab = connected_components(adj, directed=False)
    out[ok] = lab
    return out


def bundle(
    pool: pd.DataFrame,
    preds: dict[str, pd.DataFrame],
    methods: dict[str, dict],
    mode: str,
    site_km: float,
    rule_k: int,
) -> dict[str, Any]:
    """
    ``candidates.json`` from the pool of entries and the predictions of each method
    (``pred_lat``, ``pred_lon``, ``radius_90`` aligned with the pool).
    """
    pool = pool.reset_index(drop=True)
    site = site_groups(pool.ident_lat.to_numpy(float), pool.ident_lon.to_numpy(float), site_km)
    lists = {
        k: sorted(pool[c].dropna().unique().tolist())
        for k, c in (("types", "feature_type"), ("provinces", "province"))
    }
    lists["regions"] = sorted(pool.region.dropna().unique().tolist())
    lists["recensions"] = sorted(pool.recension.unique().tolist())
    pos = {k: {v: i for i, v in enumerate(vals)} for k, vals in lists.items()}
    idents, ident_idx = [], []
    for r in pool.itertuples():
        if r.identified:
            ident_idx.append(len(idents))
            idents.append(
                [
                    r.identification,
                    round(float(r.ident_lat), 5),
                    round(float(r.ident_lon), 5),
                    r.pleiades,
                    r.ident_confidence,
                ]
            )
        else:
            ident_idx.append(-1)
    entries = {
        "id": pool.catalogue_id.tolist(),
        "name": pool.name.tolist(),
        "plon": [round(float(x), 6) for x in pool.ptol_lon],
        "plat": [round(float(x), 6) for x in pool.ptol_lat],
        "rec": [pos["recensions"][x] for x in pool.recension],
        "prov": [pos["provinces"][x] for x in pool.province],
        "reg": [pos["regions"].get(x, -1) if isinstance(x, str) else -1 for x in pool.region],
        "type": [pos["types"][x] for x in pool.feature_type],
        "known": [int(x) for x in pool.known],
        "gap": [round(float(x), 3) for x in pool.gap],
        "ident": ident_idx,
        "site": [int(x) for x in site],
    }
    pred = {}
    for mid, p in preds.items():
        q90 = methods[mid]["uncertainty"]["q"]["0.9"]
        pred[mid] = {
            "lat": [round(float(x), 4) for x in p.pred_lat],
            "lon": [round(float(x), 4) for x in p.pred_lon],
            "s": [round(float(x) / q90, 4) for x in p.radius_90],
        }
    return {
        "name": "roman_cities_candidates",
        "version": __version__,
        "mode": mode,
        "source": (
            "Graßhoff & Defaux (2019), Catalog of Ptolemy's Geography "
            "(doi:10.5281/zenodo.3585758); identifications Hotham (2026) / Pleiades; "
            "data/ptolemy_catalogue_points.csv"
        ),
        **lists,
        "site_types": list(SITE_TYPES),
        "rule_modern": {"k": rule_k, "text": RULE_TEXT},
        "entries": entries,
        "idents": idents,
        "pred": pred,
    }


def validate(
    cat: CandidateCatalogue,
    methods: dict[str, dict],
    places: list[dict[str, Any]],
    tops: list[int],
    region_of=None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """
    Rank of the true entry of every known place at its real site (see module doc), for each
    method and search space (``sites``: settlements and ports, known places of those types;
    ``all``: every point feature).
    """
    e = cat.entries
    known = e.known.to_numpy()
    site = e.site.to_numpy()
    is_site = e.feature_type.isin(SITE_TYPES).to_numpy()
    entry_of = {int(k): i for i, k in enumerate(known) if k >= 0}
    rows = []
    for mid, m in methods.items():
        p = cat.pred[mid]
        u = m["uncertainty"]
        for space in ("sites", "all"):
            base = is_site if space == "sites" else np.ones(len(e), bool)
            for pi, pl in enumerate(places):
                ei = entry_of.get(pi)
                if ei is None or not base[ei] or mid not in pl["loo"]:
                    continue
                keep = base.copy()
                if site[ei] >= 0:
                    keep &= site != site[ei]
                keep[ei] = True
                idx = np.where(keep)[0]
                plat, plon = p["lat"][idx].copy(), p["lon"][idx].copy()
                t = int(np.where(idx == ei)[0][0])
                plat[t], plon[t] = pl["loo"][mid][0], pl["loo"][mid][1]
                d = haversine_km(pl["lat"], pl["lon"], plat, plon)
                score = d / p["s"][idx]
                st = score[t]
                rank = 1 + int((score < st).sum() + ((score == st) & (idx < ei)).sum())
                lvl = float(smallest_level(np.array([st]), u["cal_q"])[0])
                rows.append(
                    {
                        "method": mid,
                        "space": space,
                        "place": pl["name"],
                        "catalogue_id": e.catalogue_id.iloc[ei],
                        "region": region_of(pl) if region_of else None,
                        "rank": rank,
                        "pool": len(idx),
                        "distance_km": float(d[t]),
                        "level": lvl,
                        "in80": bool(not np.isnan(lvl) and lvl <= 0.8 + 1e-9),
                        "in90": bool(not np.isnan(lvl) and lvl <= 0.9 + 1e-9),
                    }
                )
    ranks = pd.DataFrame(rows)
    metrics: dict[str, Any] = {"methods": {}}
    for (mid, space), g in ranks.groupby(["method", "space"], sort=False):
        rec = summarise(g, tops)
        if region_of is not None:
            rec["by_region"] = {r: summarise(gr, tops) for r, gr in g.groupby("region")}
        metrics["methods"].setdefault(mid, {})[space] = rec
    return metrics, ranks


def summarise(g: pd.DataFrame, tops: list[int]) -> dict[str, Any]:
    rec: dict[str, Any] = {"n": len(g), "pool_median": float(g["pool"].median())}
    for k in tops:
        rec[f"top{k}"] = round(float((g["rank"] <= k).mean()), 4)
    rec["median_rank"] = float(g["rank"].median())
    rec["mrr"] = round(float((1.0 / g["rank"]).mean()), 4)
    rec["true_entry_in80"] = round(float(g.in80.mean()), 4)
    rec["true_entry_in90"] = round(float(g.in90.mean()), 4)
    return rec


def rule_accuracy(calc: Calculator, n: int) -> float:
    """Leave-one-out accuracy of the modern-frame province rule on the known places."""
    hits = [
        calc.assign_modern(calc.places.lat.iloc[i], calc.places.lon.iloc[i], exclude=i)["province"]
        == calc.places.province.iloc[i]
        for i in range(n)
    ]
    return float(np.mean(hits))


def hispania_pool(cat: pd.DataFrame, places: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Catalogue entries of Hispania, with the 241 known places' own coordinates."""
    c = cat[cat.chapter.astype(str).str[:4].isin(spec["chapters"])].copy()
    c = c[~c.catalogue_id.str[:7].isin(spec["exclude_sections"])]
    c = c[~c.feature_type.isin(spec["exclude_types"])].reset_index(drop=True)
    by_id = {cid: i for i, cid in enumerate(places.catalogue_id)}
    rows = []
    for r in c.itertuples():
        k = by_id.get(r.catalogue_id, -1)
        rec = {
            "catalogue_id": r.catalogue_id,
            "name": r.name,
            "ptol_lon": r.Ptolemy_Lon,
            "ptol_lat": r.Ptolemy_Lat,
            "recension": r.ptolemy_edition,
            "province": r.province,
            "region": None,
            "feature_type": r.feature_type,
            "known": k,
            "identified": bool(r.identified),
            "identification": r.identification if r.identified else "",
            "ident_lat": r.Modern_Lat,
            "ident_lon": r.Modern_Lon,
            "pleiades": "" if pd.isna(r.pleiades_id) else str(r.pleiades_id),
            "ident_confidence": r.identification_confidence if r.identified else "",
            "gap": r.recension_gap_deg,
            "original": False,
        }
        if k >= 0:  # a known place: the model's own coordinates and identification
            p = places.iloc[k]
            rec.update(
                ptol_lon=p.Ptolemy_Lon,
                ptol_lat=p.Ptolemy_Lat,
                identified=True,
                identification=rec["identification"] or str(p.City).title(),
                ident_lat=p.Modern_Lat,
                ident_lon=p.Modern_Lon,
                ident_confidence=p.confidence,
                gap=p.recension_gap_deg,
                original=bool(p.is_original98),
            )
            if p.is_original98:
                rec["recension"] = "Müller (curated)"
        rows.append(rec)
    return pd.DataFrame(rows)


def finish(calc, data: dict, metrics: dict, pool: pd.DataFrame, args) -> dict[str, Any]:
    """Common tail of both stages: counts, rule accuracy, bundle and metrics files."""
    metrics.update(
        n_entries=len(pool),
        n_identified=int(pool.identified.sum()),
        n_unidentified=int((~pool.identified).sum()),
        n_site_entries=int(pool.feature_type.isin(SITE_TYPES).sum()),
        rule_modern_loo_accuracy=rule_accuracy(calc, len(calc.places)),
    )
    data["rule_modern"]["loo_accuracy"] = metrics["rule_modern_loo_accuracy"]
    data["validation"] = {
        mid: {s: {k: v for k, v in r.items() if k != "by_region"} for s, r in rec.items()}
        for mid, rec in metrics["methods"].items()
    }
    out = Path(args.bundle) / "candidates.json"
    write_compact(data, out)
    metrics["bundle_bytes"] = out.stat().st_size
    write_json(metrics, args.metrics)
    return metrics


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--catalogue", default="data/ptolemy_catalogue_points.csv")
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--bundle", default="calculator")
    parser.add_argument("--metrics", default="outputs/calculator/candidates/metrics.json")
    parser.add_argument("--ranks", default="outputs/calculator/candidates/ranks.csv")
    args = parser.parse_args(argv)
    params = load_params()
    spec = params["candidates"]
    calc = Calculator.load(args.bundle)
    places = pd.read_csv(args.data)
    assert places.City.tolist() == calc.places.name.tolist(), "places.csv != models.json places"
    pool = hispania_pool(pd.read_csv(args.catalogue, dtype={"pleiades_id": str}), places, spec)
    df = pd.DataFrame(
        {
            "Ptolemy_Lat": pool.ptol_lat,
            "Ptolemy_Lon": pool.ptol_lon,
            "province": pool.province,
            "recension_gap_deg": pool.gap,
            "is_original98": pool.original,
        }
    )
    long = calc.predict(df, prior=True)
    preds = {mid: long[long.method == mid].reset_index(drop=True) for mid in calc.methods}
    data = bundle(pool, preds, calc.methods, "hispania", spec["site_km"], spec["rule_modern"]["k"])
    calc._catalogue = CandidateCatalogue(data)
    metrics, ranks = validate(
        calc._catalogue, calc.methods, calc.models["places"], spec["validation"]["top"]
    )
    metrics = finish(calc, data, metrics, pool, args)
    Path(args.ranks).parent.mkdir(parents=True, exist_ok=True)
    ranks.to_csv(args.ranks, index=False)
    best = metrics["methods"]["best"]["sites"]
    print(
        f"candidates -> {args.bundle}/candidates.json ({len(pool)} entries); best: rank-1 "
        f"{best['top1']:.1%}, top-5 {best['top5']:.1%}, top-10 {best['top10']:.1%}"
    )


if __name__ == "__main__":
    main()
