"""
Stage ``paper_knowledge``: where were Ptolemy's positions of Hispania good, and where poor?

Hypothesis-generating contrasts of the order-1 map (no new model is fitted):

* every zone of ``paper_ellipse_maps`` (nodes inside the hull of the 98) gets the area of its 1σ
  ellipse (π a b, km²) and the distance of the node to the modern coast;
* every town gets its leave-one-out error (km, from the residual vector of
  ``paper_ellipse_maps``) and the distance of its site to the coast;
* coastal (distance <= ``coast_km``) against inland: mean zone area, median town error,
  Mann-Whitney U on the towns; Spearman rank correlations with the distance to the coast;
* a ``northwest`` box (Gallaecia and Asturia) against the rest, and the median error by
  province; the azimuth of the zone ellipses against the modern longitude of the node.

The coast is the boundary of the Natural Earth land polygon of ``geodata`` (bbox edges removed).
No road network is available offline, so the roads hypothesis is not tested here.

    python3 -m src.paper.knowledge --data outputs/paper/data/places98.csv \\
        --maps outputs/paper/ellipse_maps --geodata data/geodata \\
        --output-dir outputs/paper/knowledge
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.paper.ellipses_cov import km_xy
from src.utils.io import write_json
from src.utils.params import load_params


def coast_distance_km(cache_dir: str, lat, lon) -> np.ndarray:
    """Distance (km, UTM 30N) of each point to the coast of the land polygon."""
    import shapely
    from shapely.geometry import box

    from src.site_prior import Land

    bbox = (-12, 34, 6, 46)
    land = Land.from_cache(cache_dir, bbox=bbox)
    c = km_xy([bbox[1], bbox[3], bbox[1], bbox[3]], [bbox[0], bbox[0], bbox[2], bbox[2]])
    frame = box(c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()).exterior
    coast = land.geom.boundary.difference(frame.buffer(5.0))
    xy = km_xy(lat, lon)
    return shapely.distance(coast, shapely.points(xy[:, 0], xy[:, 1]))


def _in_box(lat, lon, b: dict) -> np.ndarray:
    return (
        (np.asarray(lon) >= b["lon_min"])
        & (np.asarray(lon) <= b["lon_max"])
        & (np.asarray(lat) >= b["lat_min"])
        & (np.asarray(lat) <= b["lat_max"])
    )


def run_knowledge(df, zones, cities, cfg, geodata) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    z = zones[(zones.degree == 1) & zones.inside].copy()
    z["area_km2"] = np.pi * z.a_km * z.b_km
    z["coast_km"] = coast_distance_km(geodata, z.lat, z.lon)
    c = cities[cities.degree == 1].set_index("City").loc[df.City].reset_index()
    t = df[["City", "province", "Modern_Lat", "Modern_Lon"]].copy()
    t["error_km"] = np.hypot(c.east_km, c.north_km).to_numpy()
    t["coast_km"] = coast_distance_km(geodata, t.Modern_Lat, t.Modern_Lon)
    ck = float(cfg["coast_km"])
    t["coastal"], z["coastal"] = t.coast_km <= ck, z.coast_km <= ck
    nw = cfg["northwest"]
    t["northwest"] = _in_box(t.Modern_Lat, t.Modern_Lon, nw)
    z["northwest"] = _in_box(z.lat, z.lon, nw)
    tc, ti = t[t.coastal], t[~t.coastal]
    mw = stats.mannwhitneyu(tc.error_km, ti.error_km)
    sp_t = stats.spearmanr(t.coast_km, t.error_km)
    sp_z = stats.spearmanr(z.coast_km, z.area_km2)
    tn, tr = t[t.northwest], t[~t.northwest]
    mw_nw = stats.mannwhitneyu(tn.error_km, tr.error_km)
    az = z.azimuth_deg.to_numpy() % 180
    sp_az = stats.spearmanr(z.lon, az)
    metrics = {
        "coast_km": ck,
        "towns": {
            "n_coastal": int(len(tc)),
            "n_inland": int(len(ti)),
            "median_error_coastal_km": float(tc.error_km.median()),
            "median_error_inland_km": float(ti.error_km.median()),
            "mannwhitney_p": float(mw.pvalue),
            "spearman_rho_coast": float(sp_t.statistic),
            "spearman_p_coast": float(sp_t.pvalue),
            "n_northwest": int(len(tn)),
            "median_error_northwest_km": float(tn.error_km.median()),
            "median_error_rest_km": float(tr.error_km.median()),
            "mannwhitney_p_northwest": float(mw_nw.pvalue),
            "median_error_by_province_km": {
                k: float(v) for k, v in t.groupby("province").error_km.median().items()
            },
        },
        "zones": {
            "n": int(len(z)),
            "n_coastal": int(z.coastal.sum()),
            "mean_area_coastal_km2": float(z[z.coastal].area_km2.mean()),
            "mean_area_inland_km2": float(z[~z.coastal].area_km2.mean()),
            "area_ratio_inland_coastal": float(
                z[~z.coastal].area_km2.mean() / z[z.coastal].area_km2.mean()
            ),
            "spearman_rho_coast": float(sp_z.statistic),
            "spearman_p_coast": float(sp_z.pvalue),
            "mean_area_northwest_km2": float(z[z.northwest].area_km2.mean())
            if z.northwest.any()
            else None,
            "mean_area_rest_km2": float(z[~z.northwest].area_km2.mean()),
            "min_area_km2": float(z.area_km2.min()),
            "max_area_km2": float(z.area_km2.max()),
            "spearman_rho_azimuth_lon": float(sp_az.statistic),
            "spearman_p_azimuth_lon": float(sp_az.pvalue),
        },
    }
    return metrics, z, t


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--maps", default="outputs/paper/ellipse_maps")
    ap.add_argument("--geodata", default="data/geodata")
    ap.add_argument("--output-dir", default="outputs/paper/knowledge")
    args = ap.parse_args(argv)
    cfg = load_params()["paper"]["knowledge"]
    df = pd.read_csv(args.data)
    m = Path(args.maps)
    metrics, z, t = run_knowledge(
        df, pd.read_csv(m / "zones.csv"), pd.read_csv(m / "cities.csv"), cfg, args.geodata
    )
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    z.to_csv(out / "zones.csv", index=False)
    t.to_csv(out / "towns.csv", index=False)
    write_json(metrics, out / "metrics.json")
    print(metrics)


if __name__ == "__main__":
    main()
