"""
Report-only check of ellipses on the Empire leave-one-out residuals (not part of the pipeline).

The Empire cells are scored leave-one-out with the radii of ``src/empire``; re-running its nested
calibration for ellipses is expensive, so this script does a cheaper split-conformal test on the
out-of-sample residual vectors of ``outputs/empire/cv``: repeatedly split the sites 50/50 at
random, estimate Sigma (global, or per region shrunk to the global one) and the conformal
quantile on one half, and score the other half. Plain scores (no difficulty scale), so the
circle is the plain conformal circle of the same half. Prints a markdown report.

    PYTHONPATH=. uv run python scripts/empire_ellipse_check.py [--repeats 200]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.ellipse_report import anisotropy, bootstrap_ratio
from src.ellipses import (
    EllipseUncertainty,
    ellipse_area,
    plane_km,
    residual_km,
)
from src.uncertainty import conformal_quantile


def _load(cv_dir: Path, model: str, post: str) -> pd.DataFrame:
    p = pd.read_csv(cv_dir / model / "predictions.csv")
    p = p[p.post == post].reset_index(drop=True)
    r = residual_km(p.true_lat, p.true_lon, p.pred_lat, p.pred_lon)
    return p.assign(east_km=r[:, 0], north_km=r[:, 1])


def split_test(p: pd.DataFrame, repeats: int, seed: int = 0, kappa: float = 10.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    res = p[["east_km", "north_km"]].to_numpy()
    pos = plane_km(p.pred_lat, p.pred_lon)
    reg = p.region.to_numpy()
    rows = []
    for _ in range(repeats):
        perm = rng.permutation(len(p))
        cal, te = perm[: len(p) // 2], perm[len(p) // 2 :]
        err_cal, err_te = np.hypot(*res[cal].T), np.hypot(*res[te].T)
        for lv in (0.8, 0.9):
            r = conformal_quantile(err_cal, lv)
            rows.append(("circle", lv, (err_te <= r).mean(), np.pi * r**2, np.nan))
        for variant in ("global", "province"):
            eu = EllipseUncertainty(variant, adaptive=False, kappa=kappa).fit(
                pos[cal], reg[cal], res[cal]
            )
            sig = eu.sigma(pos[te], reg[te])
            d = eu.score(res[te], sig)
            for lv in (0.8, 0.9):
                rows.append(
                    (
                        "ellipse-" + ("region" if variant == "province" else variant),
                        lv,
                        (d <= eu.q_[lv]).mean(),
                        ellipse_area(sig, eu.q_[lv]).mean(),
                        np.nan,
                    )
                )
    out = pd.DataFrame(rows, columns=["region_rule", "level", "coverage", "mean_area", "x"])
    return out.groupby(["region_rule", "level"]).agg(
        coverage=("coverage", "mean"), mean_area_km2=("mean_area", "mean")
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cv-dir", default="outputs/empire/cv")
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--bootstrap", type=int, default=1000)
    a = ap.parse_args()
    cv = Path(a.cv_dir)
    print("# Empire: residual anisotropy and circle vs ellipse (report only, not validated)\n")
    for model, post in (("global", "none"), ("global", "prior"), ("province_pooled", "prior")):
        p = _load(cv, model, post)
        an = anisotropy(p[["east_km", "north_km"]].to_numpy())
        lo, hi = bootstrap_ratio(p[["east_km", "north_km"]].to_numpy(), False, a.bootstrap, 0)
        print(f"## {model} / {post} (n = {len(p)} sites)\n")
        print(
            f"eigenvalue ratio {an['eigenvalue_ratio']:.2f} (95% CI {lo:.2f}-{hi:.2f}), "
            f"axis ratio {an['axis_ratio']:.2f}, "
            f"major axis azimuth {an['azimuth_major_deg']:.0f} deg, "
            f"RMS east {an['rms_east_km']:.0f} km, north {an['rms_north_km']:.0f} km, "
            f"bias ({an['bias_east_km']:.1f}, {an['bias_north_km']:.1f}) km\n"
        )
        t = split_test(p, a.repeats)
        circ = t.loc["circle"]
        print(
            "| region rule | level | coverage | mean area km2 | area / circle |\n"
            "|---|---|---|---|---|"
        )
        for (rule, lv), r in t.iterrows():
            ratio = r.mean_area_km2 / circ.loc[lv].mean_area_km2
            print(
                f"| {rule} | {lv:.0%} | {r.coverage:.3f} | {r.mean_area_km2:,.0f} | {ratio:.3f} |"
            )
        if model == "province_pooled":
            print("\nper region (eigenvalue ratio, east/north RMS km):\n")
            for reg, g in p.groupby("region"):
                x = anisotropy(g[["east_km", "north_km"]].to_numpy())
                print(
                    f"- {reg} (n={len(g)}): ratio {x['eigenvalue_ratio']:.2f}, "
                    f"azimuth {x['azimuth_major_deg']:.0f}, RMS {x['rms_east_km']:.0f} / "
                    f"{x['rms_north_km']:.0f}"
                )
        print()


if __name__ == "__main__":
    main()
