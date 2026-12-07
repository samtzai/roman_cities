"""
Stage ``paper_tables``: LaTeX tables and the number macros of the Hispania paper.

Reads the outputs of the ``paper_*`` stages and writes ``tables/Table_*.tex`` (booktabs, body),
``tables/Table_S*.tex`` (supplementary) and ``numbers.tex`` (``\\newcommand`` macros used in the
text, so every number in the manuscript comes from the pipeline).

    python3 -m src.paper.tables --paper-dir outputs/paper --output-dir outputs/paper/tables
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _p(p: float) -> str:
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _tab(cols: str, head: str, rows: list[str], caption: str, label: str) -> str:
    body = "\n".join(rows)
    return (
        f"\\begin{{table}}[!htbp]\n\\centering\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
        f"\\resizebox{{\\textwidth}}{{!}}{{%\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n"
        f"{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}}}\n\\end{{table}}\n"
    )


def table_orders(t: pd.DataFrame, nested: pd.DataFrame) -> str:
    rows = []
    for _, r in t.iterrows():
        rows.append(
            f"{int(r.degree)} & {int(r.p_joint)} & {r.adj_r2_lat:.4f} & {r.adj_r2_lon:.4f}"
            f" & {r.aic_joint:.1f} & {r.bic_joint:.1f} & {r.loo_mae_km:.1f}"
            f" & {r.kfold_mae_km:.1f} & {r.spatial_mae_km:.1f} & {r.loo_q90_km:.0f} \\\\"
        )
    lrt = nested[nested.test == "LRT_joint"]
    note = "; ".join(
        f"{int(r.a)} vs {int(r.b)}: $\\chi^2_{{{int(r.df)}}}={r.stat:.1f}$, $p={_p(r.p)}$"
        for _, r in lrt.iterrows()
    )
    cap = (
        "Polynomial order of the map (98 cities). $p$: coefficients of both equations; "
        "AIC/BIC: joint bivariate Gaussian likelihood; MAE: mean great-circle error (km) under "
        "leave-one-out (LOO), 10-fold cross-validation repeated 20 times and 10 spatial "
        f"blocks; P90: 90th percentile of the LOO error. Nested likelihood-ratio tests: {note}."
    )
    return _tab(
        "rrrrrrrrrr",
        "Order & $p$ & adj.\\ $R^2$ lat & adj.\\ $R^2$ lon & AIC & BIC & "
        "LOO MAE & 10-fold MAE & Block MAE & LOO P90",
        rows,
        cap,
        "tab:s-orders",
    )


def table_assumptions(tests: pd.DataFrame) -> str:
    keep = [
        "Rainbow",
        "Harvey-Collier",
        "RESET (power 2)",
        "RESET (power 3)",
        "Shapiro-Wilk",
        "Jarque-Bera",
        "Breusch-Pagan",
        "White",
        "Goldfeld-Quandt",
        "Ljung-Box lag 1 (catalogue order)",
        "Runs test (catalogue order)",
    ]
    rows = []
    for name in keep:
        a = tests[(tests.test == name) & (tests.coord == "lat")].iloc[0]
        b = tests[(tests.test == name) & (tests.coord == "lon")].iloc[0]
        rows.append(
            f"{a.family} & {name} & {_p(a.p)} & {_p(a.p_holm)} & {_p(b.p)} & {_p(b.p_holm)} \\\\"
        )
    for name in ("Mardia skewness", "Mardia kurtosis", "Henze-Zirkler"):
        a = tests[tests.test == name].iloc[0]
        rows.append(
            f"bivariate normality & {name} & \\multicolumn{{4}}{{c}}{{$p={_p(a.p)}$, "
            f"Holm {_p(a.p_holm)}}} \\\\"
        )
    cap = (
        "Assumptions of the order-1 map: $p$-values per equation, raw and Holm-adjusted over "
        f"the {len(tests)} tests of the battery (full list in the supplementary material)."
    )
    return _tab(
        "llrrrr",
        "Family & Test & lat $p$ & lat Holm & lon $p$ & lon Holm",
        rows,
        cap,
        "tab:s-assumptions",
    )


def table_ellipse(axes: pd.DataFrame, cov: pd.DataFrame, reg: pd.DataFrame, zm: dict) -> str:
    rows = []
    for d in (1, 2, 3):
        a = axes[axes.degree == d].iloc[0]
        c1 = cov[(cov.degree == d) & (cov.sigma == "global") & (cov.role == "paper")].iloc[0]
        cb = cov[(cov.degree == d) & (cov.sigma == "spatial") & (cov.role == "paper")].iloc[0]
        r = reg[
            (reg.degree == d)
            & (reg.split == "loo")
            & (reg.region == "conformal_local")
            & np.isclose(reg.level, 0.9)
        ].iloc[0]
        rb = reg[
            (reg.degree == d)
            & (reg.split == "spatial")
            & (reg.region == "conformal_local")
            & np.isclose(reg.level, 0.9)
        ].iloc[0]
        z = zm[f"degree_{d}"]
        rows.append(
            f"{d} & {a.a_km:.1f} [{a.a_lo:.1f}, {a.a_hi:.1f}] & {a.b_km:.1f} "
            f"[{a.b_lo:.1f}, {a.b_hi:.1f}] & {a.azimuth_deg:.0f} & "
            f"{_pct(c1.observed)} [{_pct(c1.lo)}, {_pct(c1.hi)}] & {_pct(cb.observed)} & "
            f"{z['q90_sigma']:.2f} & {_pct(r.observed)} [{_pct(r.lo)}, {_pct(r.hi)}] & "
            f"{_pct(rb.observed)} & {z['n_zones']} \\\\"
        )
    cap = (
        "The 1$\\sigma$ error ellipse and the 90\\,\\% conformal region. $a$, $b$: semi-axes "
        "(km) of the 1$\\sigma$ ellipse of the full fit with 95\\,\\% pairs-bootstrap "
        "intervals; Az: azimuth of the major axis (degrees from north). Coverage: \\% of held-"
        "out cities inside (Wilson 95\\,\\% interval), expected 39.3\\,\\% at 1$\\sigma$ and "
        "$\\geq$90\\,\\% for the conformal region (radius $q$ in $\\sigma$ units, local "
        "$\\Sigma$); LOO and spatial blocks. Zones: nodes of Ptolemy's grid inside the hull "
        "of the 98."
    )
    return _tab(
        "rrrrrrrrrr",
        "Order & $a$ (km) & $b$ (km) & Az & 1$\\sigma$ LOO & "
        "1$\\sigma$ blocks & $q$ & 90\\,\\% LOO & 90\\,\\% blocks & Zones",
        rows,
        cap,
        "tab:ellipse",
    )


def table_s_tests(tests: pd.DataFrame) -> str:
    rows = [
        f"{r.family} & {r.test} & {r.coord} & {r.stat:.3f} & {_p(r.p)} & {_p(r.p_holm)} \\\\"
        for _, r in tests.iterrows()
    ]
    return _tab(
        "lllrrr",
        "Family & Test & Coord. & Statistic & $p$ & Holm",
        rows,
        "Full battery of assumption tests of the order-1 map.",
        "tab:s-tests",
    )


def table_s_coverage(cov: pd.DataFrame) -> str:
    rows = [
        f"{int(r.degree)} & {r.sigma.replace('_', ' ')} & {r.k:.0f} & {_pct(r.expected)} & "
        f"{_pct(r.observed)} & [{_pct(r.lo)}, {_pct(r.hi)}] & {_p(r.binom_p)} \\\\"
        for _, r in cov.iterrows()
    ]
    return _tab(
        "rlrrrrr",
        "Order & $\\Sigma$ & $k$ & Expected & Observed & Wilson 95\\,\\% & Binomial $p$",
        rows,
        "Leave-one-out coverage of the $k\\sigma$ ellipse per "
        "covariance variant ($k=3$: tail diagnostic only).",
        "tab:s-coverage",
    )


def table_s_coefs(c: pd.DataFrame) -> str:
    rows = [
        f"{r.coord} & {r.term} & {r.ols:.4f} & {r.ols_se:.4f} & {r.hc3_se:.4f} & "
        f"{r.boot_se:.4f} & {r.jack_se:.4f} & {r.huber:.4f} & {r.tukey:.4f} \\\\"
        for _, r in c.iterrows()
    ]
    return _tab(
        "llrrrrrrr",
        "Eq. & Term & OLS & s.e. & HC3 & Bootstrap & Jackknife & Huber & Tukey",
        rows,
        "Coefficients of the order-1 map on centred Ptolemaic "
        "coordinates ($x=\\lambda_P-10$, $y=\\varphi_P-40$) and their standard errors; "
        "robust M-estimates.",
        "tab:s-coefs",
    )


def table_s_moran(mo: pd.DataFrame) -> str:
    rows = [
        f"{r.weights} & {r.coord} & {r.I:.3f} & {r.z:.2f} & {_p(r.p_sim)} \\\\"
        for _, r in mo.iterrows()
    ]
    return _tab(
        "llrrr",
        "Weights & Residual & Moran's $I$ & $z$ & $p$ (9999 perm.)",
        rows,
        "Moran's $I$ of the order-1 residuals (degrees) under $k$-nearest-neighbour "
        "and distance-band weights.",
        "tab:s-moran",
    )


def table_s_nested(nt: pd.DataFrame) -> str:
    rows = [
        f"{r.test.replace('_', ' ')} & {int(r.a)} vs {int(r.b)} & {r.stat:.2f} & "
        f"{r.df:.0f} & {_p(r.p)} \\\\"
        for _, r in nt.iterrows()
    ]
    return _tab(
        "llrrr",
        "Test & Orders & Statistic & df & $p$",
        rows,
        "Nested comparisons of the polynomial orders: $F$ tests per equation and joint "
        "likelihood-ratio test.",
        "tab:s-nested",
    )


def table_s_blocks(t: pd.DataFrame) -> str:
    rows = [
        f"{int(r.degree)} & {r.loo_mae_km:.1f} & {r.kfold_mae_km:.1f} & "
        f"{r.spatial10_mae_km:.1f} & {r.spatial15_mae_km:.1f} & {r.spatial20_mae_km:.1f} & "
        f"{r.spatial_median_km:.1f} & {r.spatial_q90_km:.0f} \\\\"
        for _, r in t.iterrows()
    ]
    return _tab(
        "rrrrrrrr",
        "Order & LOO & 10-fold & 10 blocks & 15 blocks & 20 blocks & Median (10) & P90 (10)",
        rows,
        "Mean error (km) of each order under the "
        "validation schemes; spatial blocks are $k$-means clusters of the 98 towns.",
        "tab:s-blocks",
    )


def table_s_provinces(bm: dict) -> str:
    rows = [
        f"{k} & {v['n']} & {v['a_km']:.1f} & {v['b_km']:.1f} & {v['azimuth_deg']:.0f} \\\\"
        for k, v in bm["provinces"].items()
    ]
    cap = (
        f"1$\\sigma$ ellipse of each province (order-1 residuals). Box's $M$: "
        f"$\\chi^2_{{{bm['df']:.0f}}}={bm['chi2']:.2f}$, $p={_p(bm['p'])}$."
    )
    return _tab("lrrrr", "Province & $n$ & $a$ (km) & $b$ (km) & Az", rows, cap, "tab:s-prov")


METHOD_LABELS = {
    "shift": "Mean offset only",
    "lon_stretch": "Longitude stretch (Hotham F1 type) \\cite{Hotham2026}",
    "scale_shift": "Scale and shift per coordinate \\cite{Marx2012}",
    "scale_shift_province": "Scale and shift, one shift per province",
    "helmert": "Helmert similarity",
    "affine": "Affine, order 1 \\cite{Romera2020}",
    "poly2": "Polynomial, order 2",
    "poly3": "Polynomial, order 3",
    "affine_kriging": "Order 1 + kriging at the true site (oracle)",
    "affine_kriging_pred": "Order 1 + kriging at the predicted position",
}


def table_methods(t: pd.DataFrame, wil: pd.DataFrame, hot: pd.DataFrame, met: dict) -> str:
    rows = []
    for _, r in t.iterrows():
        w = wil.set_index(["method", "split"])
        hl = (
            (_p(w.loc[(r.method, "loo"), "p_holm"]), _p(w.loc[(r.method, "spatial"), "p_holm"]))
            if (r.method, "loo") in w.index
            else ("--", "--")
        )
        npar = "--" if pd.isna(r.n_params) else f"{int(r.n_params)}"
        bic = "--" if pd.isna(r.bic_joint) else f"{r.bic_joint:.1f}"
        rows.append(
            f"{METHOD_LABELS.get(r.method, r.method)} & {npar} & {bic} & {r.loo_mae_km:.1f}"
            f" & {r.loo_median_km:.1f} & {r.spatial_mae_km:.1f} & {hl[0]} & {hl[1]} \\\\"
        )
    h = hot.set_index("method")
    nh = int(h.n.iloc[0])
    ref = t.set_index("method").loc["affine"]
    note = (
        f"For reference, the in-sample median errors that Hotham reports for the {nh} of these "
        f"towns in his analysis set are {h.loc['hotham_f4', 'median_km']:.0f} km for the "
        f"longitude stretch of his Iberian map and {h.loc['hotham_shape', 'median_km']:.0f} km "
        "for its Helmert shape fit, against a LOO median of "
        f"{ref.loo_median_km_hotham_towns:.1f} km for the order-1 map on the same towns "
        "\\cite{Hotham2026}."
    )
    cap = (
        "Transformations compared on the same 98 towns, folds and error (great-circle km): "
        "$p$, parameters of the map; BIC of the joint bivariate Gaussian model (in sample); "
        "mean (MAE) and median leave-one-out (LOO) error; MAE under 10 spatial blocks; "
        "Holm-adjusted Wilcoxon $p$ against order 1. The two kriging rows krig the held-out "
        "residual at the town's true site (an oracle that measures how spatially structured the "
        "error is; the site of a lost town is unknown) and at its predicted position (what a "
        "user can do). "
        f"Read literally, Ptolemy's coordinates are {met['literal_mae_km']:.0f} km off. " + note
    )
    return _tab(
        "lrrrrrrr",
        "Transformation & $p$ & BIC & LOO MAE & LOO median & Block MAE & $p_\\mathrm{LOO}$ & "
        "$p_\\mathrm{block}$",
        rows,
        cap,
        "tab:methods",
    )


def table_assumptions_compact(tests: pd.DataFrame, sp: dict, alpha: float = 0.05) -> str:
    rows = []
    order = ["linearity", "normality", "homoscedasticity", "independence"]
    for fam in order:
        f = tests[tests.family == fam]
        b = f.loc[f.p_holm.idxmin()]
        coord = "" if b.coord == "joint" else f", {b.coord}"
        nrej = int((f.p_holm < alpha).sum())
        rows.append(
            f"{fam} & {len(f)} & {nrej} & {b.test}{coord} & {_p(b.p)} & {_p(b.p_holm)} \\\\"
        )
    mo = pd.DataFrame(sp["moran"])
    k8 = mo[mo.weights == sp["main_weights"]].set_index("coord")
    best = k8.p_sim.idxmin()
    nsig = int((mo.p_sim < alpha).sum())
    rows.append(
        f"spatial independence & {len(mo)} & {nsig} (raw) & Moran's $I$ "
        f"({sp['main_weights'].replace('knn', '')} neighbours), {best} & "
        f"{_p(k8.loc[best, 'p_sim'])} & -- \\\\"
    )
    cap = (
        f"Assumptions of the order-1 map, by family: number of tests, number rejected at 5\\,\\% "
        f"after Holm's correction over the {len(tests)} tests of the battery, and the test with "
        "the smallest adjusted $p$. Spatial independence: Moran's $I$ of both residual "
        "components under six weight matrices (9999 permutations; not part of the Holm set). "
        "Every test is listed in the supplementary material."
    )
    return _tab(
        "lrrlrr",
        "Family & Tests & Rejected & Smallest $p$ & $p$ & Holm $p$",
        rows,
        cap,
        "tab:assumptions",
    )


def table_outliers(t: pd.DataFrame, q: float) -> str:
    o = t[~t.inside_90]
    rows = []
    for _, r in o.iterrows():
        alt = []
        for rec in ("xi", "omega"):
            alt.append(f"{r[f'{rec}_d']:.2f}" if pd.notna(r.get(f"{rec}_d")) else "--")
        sim = (
            f"{r.similar_name} ({r.similar_d:.2f})"
            if isinstance(r.get("similar_name"), str)
            else "--"
        )
        rows.append(
            f"{r.City.title()} & {r.province} & {r.error_km:.0f} & {r.d_local:.2f} & "
            f"{r.nb_deviation_km:.0f} ({int(r.nb_deviation_rank)}) & {alt[0]} & {alt[1]} & "
            f"{sim} \\\\"
        )
    cap = (
        f"The {len(o)} towns outside their 90\\,\\% region (Mahalanobis distance $d>{q:.2f}$, "
        "local $\\Sigma$, leave-one-out). Error: km; deviation: distance (km) between the "
        "residual vector of the town and the median residual of its 8 nearest towns, with its "
        "rank among the 98 (1 = largest); Xi, Omega: $d$ if the town had the coordinates of "
        "that recension \\cite{Grasshoff2019}; similar name: the entry of \\emph{Geography} "
        "II.4--6 with a similar name whose coordinates give the smallest $d$."
    )
    return _tab(
        "llrrrrrl",
        "Town & Province & Error & $d$ & Deviation (rank) & Xi $d$ & Omega $d$ & "
        "Similar name ($d$)",
        rows,
        cap,
        "tab:outliers",
    )


def numbers_extra(d: dict) -> dict:
    n = {}
    cm, ct, cw = d["cmp_metrics"], d["cmp_table"].set_index("method"), d["cmp_wil"]
    w = cw.set_index(["method", "split"])
    names = {
        "shift": "Shift",
        "lon_stretch": "LonStretch",
        "scale_shift": "ScaleShift",
        "scale_shift_province": "ScaleShiftProv",
        "helmert": "Helmert",
        "poly2": "PolyTwo",
        "poly3": "PolyThree",
        "affine_kriging": "Krig",
        "affine_kriging_pred": "KrigPred",
    }
    for m, k in names.items():
        if m not in ct.index:
            continue
        n[f"{k}Loo"] = f"{ct.loc[m, 'loo_mae_km']:.1f}"
        n[f"{k}Block"] = f"{ct.loc[m, 'spatial_mae_km']:.1f}"
        n[f"{k}LooHolm"] = _p(w.loc[(m, "loo"), "p_holm"])
        n[f"{k}BlockHolm"] = _p(w.loc[(m, "spatial"), "p_holm"])
    n["LiteralMae"] = f"{cm['literal_mae_km']:.0f}"
    hot = pd.DataFrame(cm["hotham"]["rows"]).set_index("method")
    n["HothamN"] = str(cm["hotham"]["n_towns"])
    for c, k in (("f1", "One"), ("f2", "Two"), ("f3", "Three"), ("f4", "Four"), ("shape", "Shape")):
        n[f"Hotham{k}"] = f"{hot.loc[f'hotham_{c}', 'median_km']:.0f}"
    n["LooMedHotTowns"] = f"{ct.loc['affine', 'loo_median_km_hotham_towns']:.1f}"
    n["HelmertBic"] = f"{ct.loc['helmert', 'bic_joint']:.1f}"
    kn = d["knowledge"]
    tw, zn = kn["towns"], kn["zones"]
    n["CoastKm"] = f"{kn['coast_km']:.0f}"
    n["NCoastal"], n["NInland"] = str(tw["n_coastal"]), str(tw["n_inland"])
    n["ErrCoastal"] = f"{tw['median_error_coastal_km']:.0f}"
    n["ErrInland"] = f"{tw['median_error_inland_km']:.0f}"
    n["CoastMWp"] = _p(tw["mannwhitney_p"])
    n["CoastRho"], n["CoastRhop"] = f"{tw['spearman_rho_coast']:.2f}", _p(tw["spearman_p_coast"])
    n["NZoneCoastal"] = str(zn["n_coastal"])
    n["ZoneAreaCoastal"] = f"{zn['mean_area_coastal_km2']:.0f}"
    n["ZoneAreaInland"] = f"{zn['mean_area_inland_km2']:.0f}"
    n["ZoneAreaRatio"] = f"{zn['area_ratio_inland_coastal']:.2f}"
    n["ZoneAreaRho"] = f"{zn['spearman_rho_coast']:.2f}"
    n["ZoneAreaRhop"] = _p(zn["spearman_p_coast"])
    n["ZoneAreaMin"], n["ZoneAreaMax"] = f"{zn['min_area_km2']:.0f}", f"{zn['max_area_km2']:.0f}"
    n["NNorthwest"] = str(tw["n_northwest"])
    n["ErrNorthwest"] = f"{tw['median_error_northwest_km']:.0f}"
    n["ErrRest"] = f"{tw['median_error_rest_km']:.0f}"
    n["Northwestp"] = _p(tw["mannwhitney_p_northwest"])
    for prov, v in tw["median_error_by_province_km"].items():
        n[f"Err{prov}"] = f"{v:.0f}"
    n["AzLonRho"], n["AzLonp"] = (
        f"{zn['spearman_rho_azimuth_lon']:.2f}",
        _p(zn["spearman_p_azimuth_lon"]),
    )
    z1 = d["zones"]["degree_1"]
    n["ZoneLenMin"], n["ZoneLenMax"] = (
        f"{2 * z1['zone_a_km'][0]:.0f}",
        f"{2 * z1['zone_a_km'][2]:.0f}",
    )
    n["ZoneWidMin"], n["ZoneWidMax"] = (
        f"{2 * z1['zone_b_km'][0]:.0f}",
        f"{2 * z1['zone_b_km'][2]:.0f}",
    )
    n["ZoneAmax"] = f"{z1['zone_a_km'][2]:.0f}"
    sp = d["spatial"]
    n["VgPracRange"] = f"{3 * sp['variogram_fit']['range_km']:.0f}"
    n["VgNuggetShare"] = f"{100 * sp['variogram_fit']['nugget_share']:.0f}"
    n["VgFoldRange"] = f"{sp['loo']['fold_range_km_median']:.0f}"
    ol, om = d["outliers"], d["out_metrics"]
    o = ol[~ol.inside_90]
    n["MedDevAll"] = f"{om['median_nb_deviation_km_all']:.0f}"
    n["MedDevOut"] = f"{om['median_nb_deviation_km_outside']:.0f}"
    n["MaxDevRankOut"] = str(int(o.nb_deviation_rank.max()))
    rec_in = (o.get("xi_inside_90", False) == True) | (o.get("omega_inside_90", False) == True)  # noqa: E712
    n["NOutRecension"] = str(int(rec_in.sum()))
    n["NOutSimilar"] = str(int((o.get("similar_inside_90", False) == True).sum()))  # noqa: E712
    reg = d["reg"]
    for split, k in (("loo", "Loo"), ("spatial", "Blocks")):
        for region, kk in (("conformal_local", ""), ("gaussian", "Gauss")):
            c = reg[(reg.degree == 1) & (reg.split == split) & (reg.region == region)]
            n[f"CalGap{kk}{k}"] = f"{100 * (c.observed - c.level).abs().max():.1f}"
    lv = reg[(reg.degree == 1)].level
    n["CalLevelMin"], n["CalLevelMax"] = f"{100 * lv.min():.0f}", f"{100 * lv.max():.0f}"
    return n


def numbers(d: dict) -> str:
    t, tests, sp, inf, zm, ax, cov, reg, em = (
        d[k]
        for k in ("table", "tests", "spatial", "influence", "zones", "axes", "cov", "reg", "ellm")
    )
    r1 = t[t.degree == 1].iloc[0]
    a1 = ax[ax.degree == 1].iloc[0]
    n = {}
    for deg in (1, 2, 3):
        r = t[t.degree == deg].iloc[0]
        w = "ABC"[deg - 1]
        n[f"LooMae{w}"] = f"{r.loo_mae_km:.1f}"
        n[f"BlockMae{w}"] = f"{r.spatial_mae_km:.1f}"
        n[f"KfoldMae{w}"] = f"{r.kfold_mae_km:.1f}"
        n[f"Bic{w}"] = f"{r.bic_joint:.1f}"
        c = cov[(cov.degree == deg) & (cov.sigma == "global") & (cov.role == "paper")].iloc[0]
        n[f"CovOne{w}"] = _pct(c.observed)
        z = zm[f"degree_{deg}"]
        n[f"Zones{w}"] = str(z["n_zones"])
        n[f"Qninety{w}"] = f"{z['q90_sigma']:.2f}"
        rr = reg[
            (reg.degree == deg)
            & (reg.split == "loo")
            & (reg.region == "conformal_local")
            & np.isclose(reg.level, 0.9)
        ].iloc[0]
        n[f"CovNinety{w}"] = _pct(rr.observed)
    n["AdjRlat"], n["AdjRlon"] = f"{r1.adj_r2_lat:.3f}", f"{r1.adj_r2_lon:.3f}"
    n["LooMedA"], n["LooPninetyA"] = f"{r1.loo_median_km:.1f}", f"{r1.loo_q90_km:.0f}"
    nt = d["nested"]
    for a, b, w in ((1, 2, "AB"), (2, 3, "BC")):
        row = nt[(nt.test == "LRT_joint") & (nt.a == a) & (nt.b == b)].iloc[0]
        n[f"Lrt{w}p"] = _p(row.p)
    g = lambda name, coord: tests[(tests.test == name) & (tests.coord == coord)].iloc[0]  # noqa: E731
    n["ResetLatp"], n["ResetLatHolm"] = (
        _p(g("RESET (power 3)", "lat").p),
        _p(g("RESET (power 3)", "lat").p_holm),
    )
    n["MardiaKp"], n["MardiaKHolm"] = (
        _p(g("Mardia kurtosis", "joint").p),
        _p(g("Mardia kurtosis", "joint").p_holm),
    )
    n["HZp"] = _p(g("Henze-Zirkler", "joint").p)
    n["NTests"] = str(len(tests))
    mo = pd.DataFrame(sp["moran"])
    k8 = mo[mo.weights == "knn8"].set_index("coord")
    n["MoranLon"], n["MoranLonp"] = f"{k8.loc['lon', 'I']:.3f}", _p(k8.loc["lon", "p_sim"])
    n["MoranLat"], n["MoranLatp"] = f"{k8.loc['lat', 'I']:.3f}", _p(k8.loc["lat", "p_sim"])
    n["LmErrLonp"], n["LmErrLatp"] = (
        _p(sp["lm"]["lon"]["lm_error_p"]),
        _p(sp["lm"]["lat"]["lm_error_p"]),
    )
    n["VgRange"] = f"{sp['variogram_fit']['range_km']:.0f}"
    n["GlsMae"], n["GlsWp"] = f"{sp['loo']['gls_mae_km']:.1f}", _p(sp["loo"]["wilcoxon_p"])
    n["GlsPredMae"] = f"{sp['loo']['gls_pred_mae_km']:.1f}"
    n["GlsPredWp"] = _p(sp["loo"]["gls_pred_wilcoxon_p"])
    n["LisaFdr"] = str(sum(sp["lisa_significant_fdr"].values()))
    n["NInfluential"] = str(len(inf["influential"]))
    n["LooNoInfl"] = f"{inf['loo_mae_km_without_influential_in_training']:.1f}"
    n["SigmaE"], n["SigmaN"] = f"{a1.sigma_e_km:.1f}", f"{a1.sigma_n_km:.1f}"
    n["Rho"] = f"{a1.rho:.2f}"
    n["AxisA"], n["AxisB"] = f"{a1.a_km:.1f}", f"{a1.b_km:.1f}"
    n["AxisAlo"], n["AxisAhi"] = f"{a1.a_lo:.1f}", f"{a1.a_hi:.1f}"
    n["AxisBlo"], n["AxisBhi"] = f"{a1.b_lo:.1f}", f"{a1.b_hi:.1f}"
    n["Azimuth"], n["Azlo"], n["Azhi"] = (
        f"{a1.azimuth_deg:.0f}",
        f"{a1.az_lo:.0f}",
        f"{a1.az_hi:.0f}",
    )
    n["AxisRatio"] = f"{a1.ratio:.2f}"
    n["RatioLo"], n["RatioHi"] = f"{a1.ratio_lo:.2f}", f"{a1.ratio_hi:.2f}"
    n["BoxMp"] = _p(em["box_m"]["p"])
    n["BoxMchi"] = f"{em['box_m']['chi2']:.2f}"
    tail = cov[(cov.degree == 1) & (cov.sigma == "global") & (cov.role == "tail")].iloc[0]
    n["CovThree"], n["CovThreep"] = _pct(tail.observed), _p(tail.binom_p)
    n["NBeyondThree"] = str(len(em["beyond_tail_k"]))
    n["NOutNinety"] = str(len(zm["degree_1"]["outside_90"]))
    gauss = reg[
        (reg.degree == 1)
        & (reg.split == "loo")
        & (reg.region == "gaussian")
        & np.isclose(reg.level, 0.9)
    ].iloc[0]
    n["CovGaussNinety"] = _pct(gauss.observed)
    circ = reg[
        (reg.degree == 1)
        & (reg.split == "loo")
        & (reg.region == "conformal_circle")
        & np.isclose(reg.level, 0.9)
    ].iloc[0]
    n["CircleRadius"] = f"{circ.radius:.0f}"
    bl = reg[
        (reg.degree == 1)
        & (reg.split == "spatial")
        & (reg.region == "conformal_local")
        & np.isclose(reg.level, 0.9)
    ].iloc[0]
    n["CovNinetyBlocks"] = _pct(bl.observed)
    n["AreaOne"] = f"{a1.area_1sigma_km2:.0f}"
    n.update(numbers_extra(d))
    return "\n".join(f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in n.items()) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--paper-dir", default="outputs/paper")
    ap.add_argument("--output-dir", default="outputs/paper/tables")
    args = ap.parse_args(argv)
    r = Path(args.paper_dir)
    js = lambda p: json.loads((r / p).read_text())  # noqa: E731
    d = {
        "table": pd.read_csv(r / "poly_compare/table.csv"),
        "nested": pd.read_csv(r / "poly_compare/nested_tests.csv"),
        "tests": pd.read_csv(r / "assumptions/tests.csv"),
        "spatial": js("spatial/metrics.json"),
        "influence": js("influence/metrics.json"),
        "zones": js("ellipse_maps/metrics.json"),
        "axes": pd.read_csv(r / "ellipses/axes.csv"),
        "cov": pd.read_csv(r / "ellipses/coverage.csv"),
        "ellm": js("ellipses/metrics.json"),
        "reg": pd.read_csv(r / "regions/coverage.csv"),
        "coefs": pd.read_csv(r / "influence/coefficients.csv"),
        "cmp_table": pd.read_csv(r / "compare/table.csv"),
        "cmp_wil": pd.read_csv(r / "compare/wilcoxon.csv"),
        "cmp_hot": pd.read_csv(r / "compare/hotham.csv"),
        "cmp_metrics": js("compare/metrics.json"),
        "knowledge": js("knowledge/metrics.json"),
        "outliers": pd.read_csv(r / "outliers/towns.csv"),
        "out_metrics": js("outliers/metrics.json"),
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "Table_1_methods.tex": table_methods(
            d["cmp_table"], d["cmp_wil"], d["cmp_hot"], d["cmp_metrics"]
        ),
        "Table_2_assumptions.tex": table_assumptions_compact(d["tests"], d["spatial"]),
        "Table_4_outliers.tex": table_outliers(d["outliers"], d["out_metrics"]["q90_sigma"]),
        "Table_S9_assumptions.tex": table_assumptions(d["tests"]),
        "Table_S10_orders.tex": table_orders(d["table"], d["nested"]),
        "Table_3_ellipse.tex": table_ellipse(d["axes"], d["cov"], d["reg"], d["zones"]),
        "Table_S1_tests.tex": table_s_tests(d["tests"]),
        "Table_S2_coverage.tex": table_s_coverage(d["cov"]),
        "Table_S3_coefficients.tex": table_s_coefs(d["coefs"]),
        "Table_S5_moran.tex": table_s_moran(pd.read_csv(r / "spatial/moran.csv")),
        "Table_S6_nested.tex": table_s_nested(d["nested"]),
        "Table_S7_blocks.tex": table_s_blocks(d["table"]),
        "Table_S8_provinces.tex": table_s_provinces(d["ellm"]["box_m"]),
        "numbers.tex": numbers(d),
    }
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    print((out / "numbers.tex").read_text())


if __name__ == "__main__":
    main()
