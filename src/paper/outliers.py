"""
Stage ``paper_outliers``: the towns outside their 90 % region and three checks on each.

For every town of the 98 (order-1 map, leave-one-out, local Σ and conformal radius q of
``paper_ellipse_maps``):

* neighbour coherence: the median residual vector of its ``k_neighbours`` nearest towns (modern
  sites, itself excluded) and the deviation of its own residual from it (km). A town that moves
  with its neighbours points to a shared, block-wise error; one that deviates alone points to an
  individual error (copying, identification), as in the gross-error logic of Marx (2012);
* recensions: its position predicted from the Xi and from the Omega coordinates of the
  Graßhoff-Defaux catalogue (map fitted on the other 97), the error and whether it would fall
  inside its 90 % region;
* similar names: the other entries of Hispania (Geography 2.4-2.6) whose name has a similarity
  >= ``name_similarity`` (difflib ratio), and the same check if the town had that entry's
  coordinates (a possible confusion of homonyms or a duplicate).

    python3 -m src.paper.outliers --data outputs/paper/data/places98.csv \\
        --catalogue data/ptolemy_catalogue_points.csv --output-dir outputs/paper/outliers
"""

from __future__ import annotations

import argparse
import difflib
from pathlib import Path

import numpy as np
import pandas as pd

from src.paper.core import error_km, poly_terms, residuals_en
from src.paper.ellipses_cov import km_xy
from src.paper.zones import zone_model
from src.utils.io import write_json
from src.utils.params import load_params

HISPANIA = ("2.04", "2.05", "2.06")


def _check(df, i, beta, zm, lon, lat) -> dict:
    """Error and Mahalanobis distance of town ``i`` if its Ptolemaic entry were (lon, lat)."""
    pred = poly_terms([lon], [lat], 1) @ beta
    row = df.iloc[[i]]
    r = residuals_en(row, pred)[0]
    s = zm["sigma_at"](km_xy([pred[0, 0]], [pred[0, 1]])[0], i)
    d = float(np.sqrt(r @ np.linalg.solve(s, r)))
    return {"error_km": float(error_km(row, pred)[0]), "d": d, "inside_90": d <= zm["q"]}


def run_outliers(df: pd.DataFrame, cat: pd.DataFrame, cfg: dict, zcfg: dict):
    zm = zone_model(df, 1, zcfg)
    r = zm["resid"]
    xy = km_xy(df.Modern_Lat, df.Modern_Lon)
    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, 1)
    y = df[["Modern_Lat", "Modern_Lon"]].to_numpy(float)
    hisp = cat[cat.chapter.astype(str).str[:4].isin(HISPANIA)].reset_index(drop=True)
    cat_by_id = cat.set_index("catalogue_id")
    k = int(cfg["k_neighbours"])
    dev = np.zeros(len(df))
    rows = []
    for i in range(len(df)):
        dist = np.hypot(*(xy - xy[i]).T)
        dist[i] = np.inf
        nb = np.argsort(dist)[:k]
        med = np.median(r[nb], axis=0)
        dev[i] = float(np.hypot(*(r[i] - med)))
        tr = np.r_[0:i, i + 1 : len(df)]
        beta = np.linalg.lstsq(xd[tr], y[tr], rcond=None)[0]
        row = {
            "City": df.City.iloc[i],
            "province": df.province.iloc[i],
            "error_km": float(np.hypot(*r[i])),
            "east_km": float(r[i, 0]),
            "north_km": float(r[i, 1]),
            "d_local": float(zm["d_local"][i]),
            "inside_90": bool(zm["d_local"][i] <= zm["q"]),
            "nb_east_km": float(med[0]),
            "nb_north_km": float(med[1]),
            "nb_deviation_km": dev[i],
            "nb_median_dist_km": float(np.median(dist[nb])),
        }
        cid = df.catalogue_id.iloc[i]
        if cid in cat_by_id.index:
            c = cat_by_id.loc[cid]
            for rec, lo, la in (
                ("xi", c.Ptolemy_Lon_Xi, c.Ptolemy_Lat_Xi),
                ("omega", c.Ptolemy_Lon_Omega, c.Ptolemy_Lat_Omega),
            ):
                if np.isfinite(lo) and np.isfinite(la):
                    chk = _check(df, i, beta, zm, lo, la)
                    row.update({f"{rec}_{a}": b for a, b in chk.items()})
                    row[f"{rec}_lon"], row[f"{rec}_lat"] = float(lo), float(la)
            name = str(c["name"]).lower()
            sims = [
                (difflib.SequenceMatcher(None, name, str(n).lower()).ratio(), j)
                for j, n in enumerate(hisp.name)
                if hisp.catalogue_id.iloc[j] != cid
            ]
            alts = [(s, j) for s, j in sims if s >= float(cfg["name_similarity"])]
            best = None
            for s, j in alts:
                h = hisp.iloc[j]
                chk = _check(df, i, beta, zm, h.Ptolemy_Lon, h.Ptolemy_Lat)
                if best is None or chk["d"] < best["d"]:
                    best = {**chk, "name": h["name"], "catalogue_id": h.catalogue_id, "sim": s}
            row["n_similar_names"] = len(alts)
            if best is not None:
                row.update({f"similar_{a}": b for a, b in best.items()})
        rows.append(row)
    t = pd.DataFrame(rows)
    t["nb_deviation_rank"] = t.nb_deviation_km.rank(ascending=False).astype(int)
    out = t[~t.inside_90]
    metrics = {
        "q90_sigma": float(zm["q"]),
        "k_neighbours": k,
        "outside_90": out.City.tolist(),
        "median_nb_deviation_km_all": float(np.median(dev)),
        "median_nb_deviation_km_outside": float(out.nb_deviation_km.median()),
        "outside": out.set_index("City")
        .astype(object)
        .where(out.set_index("City").notna(), None)
        .to_dict("index"),
    }
    return metrics, t


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--catalogue", default="data/ptolemy_catalogue_points.csv")
    ap.add_argument("--output-dir", default="outputs/paper/outliers")
    args = ap.parse_args(argv)
    p = load_params()
    df = pd.read_csv(args.data, dtype={"catalogue_id": str})
    cat = pd.read_csv(args.catalogue, dtype={"catalogue_id": str, "chapter": str})
    metrics, t = run_outliers(df, cat, p["paper"]["outliers"], p["paper"]["ellipse_maps"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t.to_csv(out / "towns.csv", index=False)
    write_json(metrics, out / "metrics.json")
    cols = ["City", "error_km", "d_local", "nb_deviation_km", "nb_deviation_rank", "xi_d",
            "omega_d", "similar_name", "similar_d"]  # fmt: skip
    print(t[~t.inside_90][[c for c in cols if c in t]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
