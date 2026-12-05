"""
Stage ``calibration_curve``: observed against nominal coverage at every level (reliability).

For the best method, the same leave-one-out evaluation and the same conformal procedure as the
circles (``src.run_cv``) and the ellipses (``src.run_ellipses``): in every outer fold the
training places give their inner out-of-fold calibration scores, and the conformal quantile is
taken **at each level** of ``calibration_curve.levels`` (no interpolation from 80 / 90 %). The
held-out place is inside the region at level L if its own score is at most that quantile.

Outputs (``--output-dir``):

* ``calibration_curve.csv`` - level x region (circle, ellipse_global, ellipse_province):
  observed coverage, number of places, and the binomial 95 % band of a calibrated method;
* ``calibration_curve.json`` - worst deviation from nominal per region (and where it happens);
  the 80 / 90 % values are checked against the coverage of the ``cv`` stage.

    python3 -m src.calibration_curve --output-dir outputs/reports/ellipses
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom

import src.run_ellipses as rell
from src.ellipses import EllipseUncertainty, plane_km, residual_km
from src.metrics import haversine_km
from src.model import build_model
from src.splits import load_folds
from src.uncertainty import CityUncertainty, conformal_quantile
from src.utils.io import read_json, write_json
from src.utils.params import load_params

REGIONS = ("circle", "ellipse_global", "ellipse_province")


def level_grid(lo: float, hi: float, step: float) -> np.ndarray:
    return np.round(np.arange(lo, hi + step / 2, step), 6)


def fold_hits(job, levels: np.ndarray, post: str) -> dict[str, np.ndarray]:
    """Inside / outside at every level for the held-out place of one fold, per region."""
    repeat, fold, train_idx, test_idx = job
    cell = rell._CELL
    df = cell.places
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    if cell.subset == "original":
        train = train[train.is_original98.astype(bool)]
    seed = cell.seed + 1000 * repeat + fold

    def make():
        return build_model(cell.model_spec)

    oof = rell.oof_predictions(train, make, cell.inner_folds, seed)
    resid = residual_km(train.Modern_Lat, train.Modern_Lon, oof[:, 0], oof[:, 1])
    err = haversine_km(train.Modern_Lat, train.Modern_Lon, oof[:, 0], oof[:, 1])
    unc = CityUncertainty(**cell.uncertainty).fit(train, err)  # as in src.run_cv
    s_train, s_test = rell.train_scale(unc, train, err), float(unc.scale(test)[0])
    st = cell.stored[
        (cell.stored.fold == fold) & (cell.stored.repeat == repeat) & (cell.stored.post == post)
    ].iloc[0]
    lat, lon = float(st.pred_lat), float(st.pred_lon)
    out = {}
    # circle: score e / s, calibration scores of CityUncertainty
    e_test = float(haversine_km(test.Modern_Lat, test.Modern_Lon, [lat], [lon])[0])
    q = np.array([conformal_quantile(unc.cal_scores_, lv) for lv in levels])
    out["circle"] = e_test / s_test <= q
    r_test = residual_km(test.Modern_Lat, test.Modern_Lon, [lat], [lon])
    prov_train = train.province.fillna("Unknown").to_numpy()
    prov_test = test.province.fillna("Unknown").to_numpy()
    for variant in ("global", "province"):
        eu = EllipseUncertainty(
            variant, cell.uncertainty["levels"], True, cell.ellipses["kappa"],
            cell.ellipses["k_local"],
        ).fit(plane_km(train.Modern_Lat, train.Modern_Lon), prov_train, resid, s_train)  # fmt: skip
        sig = eu.sigma(plane_km([lat], [lon]), prov_test)
        t = float(eu.score(r_test, sig, np.array([s_test]))[0])
        q = np.array([conformal_quantile(eu.cal_scores_, lv) for lv in levels])
        out[f"ellipse_{variant}"] = t <= q
    return out


def _job(args):
    from threadpoolctl import threadpool_limits

    job, levels, post = args
    with threadpool_limits(1):
        return fold_hits(job, levels, post)


def binomial_band(n: int, levels: np.ndarray, conf: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Central ``conf`` range of the observed coverage of a calibrated method (n places)."""
    a = (1 - conf) / 2
    return binom.ppf(a, n, levels) / n, binom.ppf(1 - a, n, levels) / n


def curve_table(hits: dict[str, np.ndarray], levels: np.ndarray) -> pd.DataFrame:
    """``hits[region]``: (n places, n levels) booleans -> long table with the band."""
    n = len(next(iter(hits.values())))
    lo, hi = binomial_band(n, levels)
    rows = []
    for region, h in hits.items():
        cov = h.mean(axis=0)
        for j, lv in enumerate(levels):
            rows.append(
                {"region": region, "level": lv, "coverage": cov[j], "n": n,
                 "band_lo": lo[j], "band_hi": hi[j]}
            )  # fmt: skip
    return pd.DataFrame(rows)


def worst_deviation(curve: pd.DataFrame) -> dict:
    out = {}
    for region, g in curve.groupby("region", sort=False):
        dev = g.coverage - g.level
        i = dev.abs().idxmax()
        out[region] = {
            "max_abs_deviation": float(abs(dev[i])),
            "at_level": float(g.level[i]),
            "signed": float(dev[i]),
            "mean_deviation": float(dev.mean()),
            "share_levels_outside_band": float(
                ((g.coverage < g.band_lo) | (g.coverage > g.band_hi)).mean()
            ),
        }
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", default="outputs/data/places.csv")
    parser.add_argument("--splits", default="outputs/splits/splits.json")
    parser.add_argument("--cv-dir", default="outputs/cv")
    parser.add_argument("--best", default="outputs/reports/best.json")
    parser.add_argument("--output-dir", default="outputs/reports/ellipses")
    args = parser.parse_args(argv)
    params = load_params()
    cfg = params["calibration_curve"]
    best = read_json(args.best)["best"]
    levels = level_grid(*cfg["levels"])
    stored = pd.read_csv(
        Path(args.cv_dir) / "loo" / best["data"] / best["model"] / "predictions.csv"
    )
    rell._CELL = rell.Cell(
        places=pd.read_csv(args.data),
        subset=params["data_variants"][best["data"]]["subset"],
        model_spec=params["models"][best["model"]],
        uncertainty=params["uncertainty"],
        ellipses=params["ellipses"],
        inner_folds=params["cv"]["inner_folds"],
        seed=params["random_seed"],
        stored=stored,
    )
    jobs = [(f, levels, best["post"]) for f in load_folds(args.splits, "loo")]
    workers = params["computing"]["cpu_workers"]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork")) as ex:
            res = list(ex.map(_job, jobs))
    else:
        res = [_job(j) for j in jobs]
    hits = {r: np.stack([x[r] for x in res]) for r in REGIONS}
    curve = curve_table(hits, levels)
    # the circle at 80 / 90 % must be exactly the coverage of the cv stage
    ref = stored[stored.post == best["post"]]
    for lv in params["uncertainty"]["levels"]:
        got = curve[(curve.region == "circle") & np.isclose(curve.level, lv)].coverage.iloc[0]
        want = ref[f"inside_{int(round(100 * lv))}"].mean()
        if not np.isclose(got, want):
            raise RuntimeError(f"circle coverage at {lv}: {got} != cv stage {want}")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    curve.to_csv(out / "calibration_curve.csv", index=False)
    summary = {"best": best, "levels": [float(levels[0]), float(levels[-1])],
               "worst": worst_deviation(curve)}  # fmt: skip
    write_json(summary, out / "calibration_curve.json")
    for r, w in summary["worst"].items():
        print(f"{r:<17} max |obs - nominal| {w['max_abs_deviation']:.3f} at {w['at_level']:.2f}")


if __name__ == "__main__":
    main()
