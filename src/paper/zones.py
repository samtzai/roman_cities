"""
Stage ``paper_ellipse_maps``: the 68 % and 95 % conformal regions by zones.

One ellipse per zone, not per city: the zones are the nodes of Ptolemy's own graticule (every
``grid_step``-th meridian of 2°–21° E and parallel of 35°–46° N), mapped to modern coordinates by
the full fit of each order. Only nodes inside the convex hull of the 98 cities (buffered by
``hull_buffer_km``) and on land are kept: nothing is extrapolated. At every node the shape is the
local Σ of the leave-one-out residual vectors of the ``k_local`` cities whose predictions are
nearest to the node, shrunk to the global Σ with ``kappa`` (as in ``paper_regions``). Each
radius is the conformal quantile of the 98 leave-one-out scores (each city scored with the local
Σ of its neighbours without itself), at every level of ``conformal_levels`` (68 %, 90 % and 95 %;
the paper reports the 68 % region, ``q68``, as the inner region and the 95 % region, ``q95``);
their out-of-sample coverage is reported by ``paper_regions``. The 1σ ellipse (Σ itself) is kept
only as a normality diagnostic.

    python3 -m src.paper.zones --data outputs/paper/data/places98.csv \\
        --geodata data/geodata --output-dir outputs/paper/ellipse_maps
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.paper.core import conformal_quantile, ellipse_axes, poly_terms
from src.paper.ellipses_cov import km_xy, shrink
from src.paper.regions import loo_residuals
from src.utils.io import write_json
from src.utils.params import load_params

Y_COLS = ["Modern_Lat", "Modern_Lon"]
LONS, LATS = np.arange(2, 22), np.arange(35, 47)


def levels_of(cfg: dict) -> list[float]:
    """Conformal levels of the zone maps (``conformal_levels`` plus ``conformal_level``)."""
    levels = {float(x) for x in cfg.get("conformal_levels", [])}
    return sorted(levels | {float(cfg["conformal_level"])})


def qname(level: float) -> str:
    """Column suffix of a level: 0.9 -> ``90``, 0.95 -> ``95``."""
    return f"{round(100 * level):d}"


def zone_model(df: pd.DataFrame, degree: int, cfg: dict) -> dict:
    """LOO residuals, local Σ machinery and the conformal radius of one order."""
    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, degree)
    y = df[Y_COLS].to_numpy(float)
    n = len(df)
    r, pr = loo_residuals(xd, y, df, np.arange(n))
    xy = km_xy(pr[:, 0], pr[:, 1])
    s_g = r.T @ r / n
    k, kappa = cfg["k_local"], cfg["kappa"]

    def sigma_at(at, exclude=None):
        dist = np.hypot(*(xy - at).T)
        if exclude is not None:
            dist[exclude] = np.inf
        nb = np.argsort(dist)[:k]
        return shrink(r[nb].T @ r[nb] / k, k, s_g, kappa)

    d = np.array([np.sqrt(r[i] @ np.linalg.solve(sigma_at(xy[i], i), r[i])) for i in range(n)])
    qs = {lv: conformal_quantile(d, lv) for lv in levels_of(cfg)}
    d_g = np.sqrt(np.einsum("ij,jk,ik->i", r, np.linalg.inv(s_g), r))
    beta = np.linalg.lstsq(xd, y, rcond=None)[0]
    return {
        "degree": degree,
        "resid": r,
        "pred": pr,
        "sigma_global": s_g,
        "sigma_at": sigma_at,
        "d_local": d,
        "d_global": d_g,
        "q": qs[float(cfg["conformal_level"])],
        "qs": qs,
        "beta": beta,
    }


def zone_nodes(df: pd.DataFrame, zm: dict, cfg: dict, land=None, project=None) -> pd.DataFrame:
    import shapely

    step = int(cfg["grid_step"])
    lg, ltg = np.meshgrid(LONS[::step], LATS[::step])
    nodes = poly_terms(lg.ravel(), ltg.ravel(), zm["degree"]) @ zm["beta"]
    if project is None:
        from src.figures.basemap import project
    nx, ny = project(nodes[:, 1], nodes[:, 0])
    cx, cy = project(df.Modern_Lon.to_numpy(), df.Modern_Lat.to_numpy())
    hull = shapely.MultiPoint(list(zip(cx, cy, strict=True))).convex_hull.buffer(
        cfg["hull_buffer_km"]
    )
    area = hull if land is None else hull.intersection(land)
    keep = shapely.contains_xy(area, nx, ny)
    rows = []
    for j, (lat, lon) in enumerate(nodes):
        s = zm["sigma_at"](km_xy([lat], [lon])[0])
        a, b, az = ellipse_axes(s)
        rows.append(
            {
                "degree": zm["degree"],
                "ptol_lon": float(lg.ravel()[j]),
                "ptol_lat": float(ltg.ravel()[j]),
                "lat": lat,
                "lon": lon,
                "s_ee": s[0, 0],
                "s_en": s[0, 1],
                "s_nn": s[1, 1],
                "a_km": a,
                "b_km": b,
                "azimuth_deg": az,
                **{f"q{qname(lv)}": q for lv, q in zm["qs"].items()},
                "inside": bool(keep[j]),
            }
        )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--geodata", default="data/geodata")
    ap.add_argument("--output-dir", default="outputs/paper/ellipse_maps")
    args = ap.parse_args(argv)
    from src.figures.basemap import Basemap

    cfg = load_params()["paper"]["ellipse_maps"]
    df = pd.read_csv(args.data)
    land = Basemap.from_cache(args.geodata).land
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    zs, cities, met = [], [], {}
    for d in cfg["degrees"]:
        zm = zone_model(df, d, cfg)
        z = zone_nodes(df, zm, cfg, land)
        zs.append(z)
        ins = {qname(lv): zm["d_local"] <= q for lv, q in zm["qs"].items()}
        cities.append(
            pd.DataFrame(
                {
                    "City": df.City,
                    "degree": d,
                    "pred_lat": zm["pred"][:, 0],
                    "pred_lon": zm["pred"][:, 1],
                    "east_km": zm["resid"][:, 0],
                    "north_km": zm["resid"][:, 1],
                    "d_local": zm["d_local"],
                    "d_global": zm["d_global"],
                    **{f"inside_{k}": v for k, v in ins.items()},
                }
            )
        )
        zi = z[z.inside]
        met[f"degree_{d}"] = {
            "n_zones": int(len(zi)),
            **{f"q{k}_sigma": float(zm["qs"][lv]) for lv in zm["qs"] for k in [qname(lv)]},
            **{f"in_sample_coverage_{k}": float(v.mean()) for k, v in ins.items()},
            "coverage_1sigma_global": float((zm["d_global"] <= 1).mean()),
            "coverage_1sigma_local": float((zm["d_local"] <= 1).mean()),
            **{f"outside_{k}": df.City[~v].tolist() for k, v in ins.items()},
            "zone_a_km": [float(zi.a_km.min()), float(zi.a_km.median()), float(zi.a_km.max())],
            "zone_b_km": [float(zi.b_km.min()), float(zi.b_km.median()), float(zi.b_km.max())],
            "sigma_global": zm["sigma_global"].tolist(),
        }
    pd.concat(zs).to_csv(out / "zones.csv", index=False)
    pd.concat(cities).to_csv(out / "cities.csv", index=False)
    write_json(met, out / "metrics.json")
    for k, v in met.items():
        print(k, {a: b for a, b in v.items() if a != "sigma_global"})


if __name__ == "__main__":
    main()
