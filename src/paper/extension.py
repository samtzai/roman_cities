"""
Stage ``paper_extension``: the paper method on the 241 places of Hispania, and kriging.

The paper's procedure (order-1 affine map, zone-local 68 % and 95 % conformal regions) is refitted
and evaluated, with exactly the same code as the calculator (``src.paper_calculator.fit_area``), on
two sets of known places:

* ``h98``  - the 98 cities selected by the conservative criterion (the paper's data);
* ``h241`` - the 241 places of *Geography* II.4-6 with an identified modern location (the 98 plus
  143 places from the catalogue of Graßhoff & Defaux, whose identifications are less certain).

For each set: leave-one-out and spatial-block mean error, leave-one-out coverage of the 1σ ellipse
(normality check) and of the nested 68 % and 95 % conformal regions, and the GLS + simple-kriging
correction of the order-1 residuals applied either at each place's *true* site (an oracle: it needs
the answer) or at its order-1 *predicted* position (what can be done for an unidentified place).
For the 241, the leave-one-out error is also broken down by origin (the 98 vs the added places) and
by the identification confidence of the added places.

Writes ``metrics.json``, ``by_group.csv``, ``Table_4_extension.tex`` and ``numbers_ext.tex``.

    python3 -m src.paper.extension --data98 outputs/paper/data/places98.csv \\
        --data241 outputs/data/places.csv --geodata data/geodata \
        --output-dir outputs/paper/extension
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.paper_calculator import LATS, LONS, Y_COLS, fit_area, haversine, method_cfg
from src.utils.io import write_json
from src.utils.params import load_params


def evaluate(df: pd.DataFrame, cfg: dict, land, seed: int) -> tuple[dict, np.ndarray]:
    """Metrics of the paper method (order 1) on one set of places, and the LOO errors."""
    groups = np.arange(len(df))
    rec, met = fit_area(df, {"kind": "utm30"}, (10.0, 40.0), groups, {**cfg, "degrees": [1]},
                        land, LONS, LATS, seed, with_site_kriging=True)  # fmt: skip
    m1, kr = met["degree_1"], met["kriging"]
    y = df[Y_COLS].to_numpy(float)
    loo = np.asarray(rec["models"]["1"]["loo"])
    err = haversine(y[:, 0], y[:, 1], loo[:, 0], loo[:, 1])
    out = {
        "n": int(len(df)),
        "loo_mae_km": m1["loo_mae_km"],
        "loo_median_km": m1["loo_median_km"],
        "block_mae_km": m1["block_mae_km"],
        "cov_1sigma": m1["cov_1sigma"],
        "cov_68": m1["cov_68"],
        "cov_95": m1["cov_95"],
        "q68": m1["q68"],
        "q95": m1["q95"],
        "axes_km": m1["axes_km"],
        "kriging_pred_mae_km": kr["loo_mae_km"],
        "kriging_site_mae_km": kr["loo_mae_km_at_site"],
        "kriging_pred_cov_1sigma": kr["cov_1sigma"],
        "kriging_pred_cov_68": kr["cov_68"],
        "kriging_pred_cov_95": kr["cov_95"],
        "variogram_range_km": rec["kriging"]["range_km"],
        "variogram_nugget_share": rec["kriging"]["nugget_km2"]
        / (rec["kriging"]["nugget_km2"] + rec["kriging"]["partial_sill_km2"]),
    }
    return out, err


def by_group(df: pd.DataFrame, err: np.ndarray) -> pd.DataFrame:
    g = np.where(df.is_original98.astype(bool), "the 98", "added, " + df.confidence.astype(str))
    t = pd.DataFrame({"group": g, "err": err}).groupby("group").err.agg(["size", "mean", "median"])
    added = ~df.is_original98.astype(bool).to_numpy()
    extra = pd.DataFrame(
        {
            "size": [int(added.sum())],
            "mean": [err[added].mean()],
            "median": [np.median(err[added])],
        },
        index=["added, all"],
    )
    return pd.concat([t, extra]).rename_axis("group").reset_index()


def _f(x: float, nd: int = 1) -> str:
    return f"{x:.{nd}f}"


def table(m98: dict, m241: dict) -> str:
    rows = []
    for key, lab in (("loo_mae_km", "Leave-one-out mean error (km)"),
                     ("block_mae_km", "Spatial-block mean error (km)"),
                     ("cov_68", "68\\,\\% region coverage (\\%)"),
                     ("cov_95", "95\\,\\% region coverage (\\%)"),
                     ("q68", "68\\,\\% radius $q_{68}$ ($\\sigma$ units)"),
                     ("q95", "95\\,\\% radius $q_{95}$ ($\\sigma$ units)"),
                     ("kriging_site_mae_km", "Kriging at the true site, oracle (km)"),
                     ("kriging_pred_mae_km", "Kriging at the predicted position (km)"),
                     ("variogram_range_km", "Variogram range (km)")):  # fmt: skip
        a, b = m98[key], m241[key]
        if key.startswith("cov"):
            a, b, nd = 100 * a, 100 * b, 1
        else:
            nd = 2 if key in ("q68", "q95") else (0 if key == "variogram_range_km" else 1)
        rows.append(f"{lab} & {_f(a, nd)} & {_f(b, nd)} \\\\")
    cap = (
        "The paper method (order-1 map, zone-local 68\\,\\% and 95\\,\\% conformal regions) "
        "on the 98 selected cities and on 241 places: the 98 and 143 more places of "
        "\\emph{Geography} II.4--6 whose identifications are less certain. Errors are "
        "leave-one-out except the spatial-block row (10 $k$-means blocks); coverages are "
        "nested leave-one-out. The kriging rows correct the order-1 "
        "position with the residuals of the neighbours; with the weights at the true site the "
        "test needs the answer and cannot be used for an unidentified place."
    )
    return (
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{{cap}}}\n\\label{{tab:extension}}\n\\small\n"
        "\\begin{tabular}{lrr}\n\\toprule\n & 98 cities & 241 places \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )


def numbers(m98: dict, m241: dict, grp: pd.DataFrame) -> str:
    n = {}
    for w, m in (("Ninetyeight", m98), ("Ext", m241)):
        n[f"{w}Loo"] = _f(m["loo_mae_km"])
        n[f"{w}LooMed"] = _f(m["loo_median_km"])
        n[f"{w}Block"] = _f(m["block_mae_km"])
        n[f"{w}CovOne"] = _f(100 * m["cov_1sigma"])
        n[f"{w}CovSixtyEight"] = _f(100 * m["cov_68"])
        n[f"{w}CovNinetyFive"] = _f(100 * m["cov_95"])
        n[f"{w}QSixtyEight"] = _f(m["q68"], 2)
        n[f"{w}Qnf"] = _f(m["q95"], 2)
        n[f"{w}KrigSite"] = _f(m["kriging_site_mae_km"])
        n[f"{w}KrigPred"] = _f(m["kriging_pred_mae_km"])
        n[f"{w}VgRange"] = _f(m["variogram_range_km"], 0)
        n[f"{w}AxisA"], n[f"{w}AxisB"] = _f(m["axes_km"][0]), _f(m["axes_km"][1])
    g = grp.set_index("group")
    n["ExtNAdded"] = str(int(g.loc["added, all", "size"]))
    n["ExtMaeOrig"] = _f(g.loc["the 98", "mean"])
    n["ExtMaeAdded"] = _f(g.loc["added, all", "mean"])
    for key, w in (("certain", "Certain"), ("probable", "Probable"), ("uncertain", "Uncertain")):
        k = f"added, {key}"
        if k in g.index:
            n[f"ExtMae{w}"] = _f(g.loc[k, "mean"])
            n[f"ExtN{w}"] = str(int(g.loc[k, "size"]))
    return "\n".join(f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in n.items()) + "\n"


def main(argv: list[str] | None = None) -> None:
    from src.figures.basemap import Basemap

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data98", default="outputs/paper/data/places98.csv")
    ap.add_argument("--data241", default="outputs/data/places.csv")
    ap.add_argument("--geodata", default="data/geodata")
    ap.add_argument("--output-dir", default="outputs/paper/extension")
    args = ap.parse_args(argv)
    params = load_params()
    cfg = method_cfg(params)
    seed = int(params["random_seed"])
    land = Basemap.from_cache(args.geodata).land
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    d98, d241 = pd.read_csv(args.data98), pd.read_csv(args.data241)
    m98, _ = evaluate(d98, cfg, land, seed)
    m241, e241 = evaluate(d241, cfg, land, seed)
    grp = by_group(d241, e241)
    # the 241-place map scored on the 98 only (same evaluation set as the paper)
    m241["loo_mae_on_98_km"] = float(grp.set_index("group").loc["the 98", "mean"])
    grp.to_csv(out / "by_group.csv", index=False)
    write_json({"h98": m98, "h241": m241, "by_group": grp.to_dict("records")}, out / "metrics.json")
    (out / "Table_4_extension.tex").write_text(table(m98, m241), encoding="utf-8")
    (out / "numbers_ext.tex").write_text(numbers(m98, m241, grp), encoding="utf-8")
    print(pd.DataFrame({"h98": m98, "h241": m241}).drop(index="axes_km").round(3).to_string())
    print(grp.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
