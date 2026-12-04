"""
Stage ``residuals``: is ~65 km close to the floor, or could a finer / smoother map still gain?

For the baseline and the recommended method this stage looks at the leave-one-out (LOO) residual
vectors ``r = real site - prediction`` in km (UTM 30N east / north) of every place:

* **reference errors** - LOO error after a shift only (mean offset of the training places, as in
  figure 1b), after the method's map, and the distribution of the residual magnitude;
* **spatial structure** - empirical semivariogram ``gamma(h) = mean |r_i - r_j|² / 2`` and vector
  Moran's I ``I(h) = n / W * sum w_ij (r_i - mean).(r_j - mean) / sum |r_i - mean|²`` per distance
  bin, with a permutation test (residual vectors shuffled between places). Correlated residuals
  of nearby places mean a smooth local correction can still gain; uncorrelated residuals (a flat
  variogram at the level of the variance, Moran's I ~ 0) mean the rest is place-by-place noise
  (copying errors, identifications);
* **local correction** - an honest estimate of that gain: for every held-out place, fit the map
  (without the prior) on the other places, interpolate their training residuals at the held-out
  place's *predicted* position (inverse-distance weighting, ``k`` nearest within ``radius_km``)
  and add it. Its LOO error against the plain map is the gain a local smooth correction could
  give. The same with neighbours searched around the *real* site is an oracle upper bound.

Outputs in ``--output-dir``: ``metrics.json``, ``variogram.csv`` (plots), ``residuals.csv`` (one
row per place) and ``idw.csv`` (LOO error per IDW setting).

    python3 -m src.residuals --data outputs/data/places.csv --cv-dir outputs/cv \\
        --reports outputs/reports --output-dir outputs/reports/residuals
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.metrics import haversine_km
from src.model import MODERN, PTOLEMY, build_model
from src.site_prior import from_km, to_km
from src.utils.io import read_json, write_json
from src.utils.params import load_params


def residual_vectors(pred: pd.DataFrame) -> np.ndarray:
    """``(n, 2)`` residuals real - predicted in km (east, north)."""
    return to_km(pred.true_lat, pred.true_lon) - to_km(pred.pred_lat, pred.pred_lon)


def _pairs(xy: np.ndarray) -> np.ndarray:
    return np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))


def variogram(
    xy: np.ndarray, r: np.ndarray, bins: list[float], n_perm: int, seed: int
) -> pd.DataFrame:
    """Semivariogram and vector Moran's I per distance bin, with permutation p-values."""
    d = _pairs(xy)
    n = len(r)
    z = r - r.mean(axis=0)
    denom = (z**2).sum()
    rng = np.random.default_rng(seed)
    perms = np.stack([rng.permutation(n) for _ in range(n_perm)])
    off = ~np.eye(n, dtype=bool)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        w = ((d >= lo) & (d < hi) & off).astype(float)
        wsum = w.sum()
        if wsum == 0:
            continue
        dot = z @ z.T
        moran = n / wsum * (w * dot).sum() / denom
        sq = ((r[:, None, :] - r[None, :, :]) ** 2).sum(-1)
        gamma = 0.5 * (w * sq).sum() / wsum
        null = np.array([n / wsum * (w * (z[p] @ z[p].T)).sum() / denom for p in perms])
        rows.append(
            {
                "bin_lo_km": lo,
                "bin_hi_km": hi,
                "h_km": (lo + hi) / 2,
                "pairs": int(wsum / 2),
                "gamma_km2": float(gamma),
                "moran_i": float(moran),
                "moran_null_lo": float(np.quantile(null, 0.025)),
                "moran_null_hi": float(np.quantile(null, 0.975)),
                "p_value": float((1 + (null >= moran).sum()) / (n_perm + 1)),
            }
        )
    out = pd.DataFrame(rows)
    out["sill_km2"] = float((z**2).sum(axis=1).mean())  # variance of the vector residual
    return out


def shift_only_loo(df: pd.DataFrame, train_mask: np.ndarray) -> np.ndarray:
    """LOO error (km) of a shift only: mean modern - Ptolemy offset of the other training places."""
    off = df[MODERN].to_numpy(float) - df[PTOLEMY].to_numpy(float)
    err = np.zeros(len(df))
    for i in range(len(df)):
        m = train_mask.copy()
        m[i] = False
        s = off[m].mean(axis=0)
        p = df[PTOLEMY].to_numpy(float)[i] + s
        err[i] = haversine_km(df.Modern_Lat.iloc[i], df.Modern_Lon.iloc[i], p[0], p[1])
    return err


def idw_loo(
    df: pd.DataFrame,
    train_mask: np.ndarray,
    spec: dict[str, Any],
    radius_km: float,
    k: int,
    power: float,
    query: str = "predicted",
) -> tuple[np.ndarray, np.ndarray]:
    """
    LOO error (km) of the map and of the map + IDW of the training residuals.

    ``query = "predicted"``: neighbours are searched around the held-out place's predicted
    position (what is known for an unidentified site). ``query = "true_site"``: around its real
    site - an oracle upper bound of what a local correction could give, not achievable in use.
    """
    true_xy = to_km(df.Modern_Lat, df.Modern_Lon)
    base, corr = np.zeros(len(df)), np.zeros(len(df))
    for i in range(len(df)):
        m = train_mask.copy()
        m[i] = False
        train = df[m]
        model = build_model(spec).fit(train)
        res = true_xy[m] - to_km(*model.predict(train).T)
        p = model.predict(df.iloc[[i]])[0]
        pxy = to_km(p[0], p[1])[0]
        q = true_xy[i] if query == "true_site" else pxy
        d = np.sqrt(((true_xy[m] - q) ** 2).sum(axis=1))
        near = np.argsort(d)[:k]
        near = near[d[near] < radius_km]
        shift = np.zeros(2)
        if len(near):
            w = 1.0 / np.maximum(d[near], 1.0) ** power
            shift = (w[:, None] * res[near]).sum(axis=0) / w.sum()
        lat, lon = from_km((pxy + shift)[None, :])
        base[i] = haversine_km(df.Modern_Lat.iloc[i], df.Modern_Lon.iloc[i], p[0], p[1])
        corr[i] = haversine_km(df.Modern_Lat.iloc[i], df.Modern_Lon.iloc[i], lat[0], lon[0])
    return base, corr


def _cell(cv_dir, key) -> pd.DataFrame:
    p = pd.read_csv(Path(cv_dir) / "loo" / key["data"] / key["model"] / "predictions.csv")
    return p[p.post == key["post"]].reset_index(drop=True)


def analyse(
    places: pd.DataFrame, cv_dir: str | Path, best: dict[str, Any], params: dict[str, Any]
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """``(metrics, variogram, per-place residuals, idw)`` for the baseline and recommended cells."""
    rp = params["residuals"]
    orig = places.is_original98.astype(bool).to_numpy()
    metrics: dict[str, Any] = {}
    vario, per_place, idw_rows = [], [], []
    for name in ("baseline", "recommended"):
        key = best[name]
        pred = _cell(cv_dir, key)
        r = residual_vectors(pred)
        mag = np.sqrt((r**2).sum(axis=1))
        xy = to_km(pred.true_lat, pred.true_lon)
        sub = pred.is_original98.astype(bool).to_numpy()
        if rp["eval_set"] != "E98":
            sub = np.ones(len(pred), bool)
        v = variogram(xy[sub], r[sub], rp["bins_km"], rp["n_perm"], params["random_seed"])
        v.insert(0, "method", name)
        vario.append(v)
        per_place.append(
            pd.DataFrame(
                {
                    "method": name,
                    "City": pred.City,
                    "is_original98": pred.is_original98,
                    "true_lat": pred.true_lat,
                    "true_lon": pred.true_lon,
                    "res_east_km": r[:, 0],
                    "res_north_km": r[:, 1],
                    "err_km": mag,
                }
            )
        )
        subset = params["data_variants"][key["data"]]["subset"]
        train = orig.copy() if subset == "original" else np.ones(len(places), bool)
        shift = shift_only_loo(places, train)
        p98 = pred.is_original98.astype(bool).to_numpy()
        e98 = mag[p98]
        first = v.iloc[0]
        metrics[name] = {
            "cell": key,
            "shift_only_mae_km": float(shift[orig].mean()),
            "map_mae_km": float(e98.mean()),
            "residual_quantiles_km": {
                f"q{int(q * 100)}": float(np.quantile(e98, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)
            },
            "residual_rms_east_km": float(np.sqrt((r[p98, 0] ** 2).mean())),
            "residual_rms_north_km": float(np.sqrt((r[p98, 1] ** 2).mean())),
            "moran_first_bin": float(first.moran_i),
            "moran_first_bin_p": float(first.p_value),
            "gamma_first_bin_over_sill": float(first.gamma_km2 / first.sill_km2),
        }
        # local smooth correction: IDW of the map's training residuals (no prior)
        spec = params["models"][key["model"]]
        for query in ("predicted", "true_site"):
            for radius in rp["idw"]["radius_km"]:
                base, corr = idw_loo(
                    places, train, spec, radius, rp["idw"]["k"], rp["idw"]["power"], query
                )
                idw_rows.append(
                    {
                        "method": name,
                        "query": query,
                        "radius_km": radius,
                        "map_mae_km": float(base[orig].mean()),
                        "idw_mae_km": float(corr[orig].mean()),
                        "gain_km": float(base[orig].mean() - corr[orig].mean()),
                        "share_better": float((corr[orig] < base[orig]).mean()),
                    }
                )
    idw = pd.DataFrame(idw_rows)
    for name in metrics:
        g = idw[idw.method == name]
        metrics[name]["idw_map_mae_km"] = float(g.map_mae_km.iloc[0])
        for query in ("predicted", "true_site"):
            metrics[name][f"idw_{query}"] = {
                f"r{int(r.radius_km)}": {"mae_km": r.idw_mae_km, "gain_km": r.gain_km}
                for r in g[g["query"] == query].itertuples()
            }
    return (
        metrics,
        pd.concat(vario, ignore_index=True),
        pd.concat(per_place, ignore_index=True),
        idw,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--cv-dir", default="outputs/cv")
    parser.add_argument("--reports", default="outputs/reports")
    parser.add_argument("--output-dir", default="outputs/reports/residuals")
    args = parser.parse_args(argv)
    params = load_params()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    places = pd.read_csv(args.data)
    best = read_json(Path(args.reports) / "best.json")
    metrics, vario, per_place, idw = analyse(places, args.cv_dir, best, params)
    write_json(metrics, out / "metrics.json")
    vario.to_csv(out / "variogram.csv", index=False)
    per_place.to_csv(out / "residuals.csv", index=False)
    idw.to_csv(out / "idw.csv", index=False)
    for name, m in metrics.items():
        gains = ", ".join(f"{k}: {v['gain_km']:+.1f}" for k, v in m["idw_predicted"].items())
        oracle = ", ".join(f"{k}: {v['gain_km']:+.1f}" for k, v in m["idw_true_site"].items())
        print(
            f"{name}: shift-only {m['shift_only_mae_km']:.1f} km, map {m['map_mae_km']:.1f} km, "
            f"Moran's I (first bin) {m['moran_first_bin']:.3f} (p={m['moran_first_bin_p']:.3f}), "
            f"IDW gain {gains} (oracle {oracle})"
        )


if __name__ == "__main__":
    main()
