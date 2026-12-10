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
from scipy import stats

LEVEL = 0.95  # the outer conformal region of the paper (params: paper.regions.level)
INNER = 0.68  # the inner conformal region (params: paper.ellipse_maps.inner_level)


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
        "tab:orders",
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
        "tab:assumptions",
    )


def table_ellipse(axes: pd.DataFrame, cov: pd.DataFrame, reg: pd.DataFrame, zm: dict) -> str:
    def rg(d, split, level):
        return reg[(reg.degree == d) & (reg.split == split) & (reg.region == "conformal_local")
                   & np.isclose(reg.level, level)].iloc[0]  # fmt: skip

    rows = []
    for d in (1, 2, 3):
        a = axes[axes.degree == d].iloc[0]
        c1 = cov[(cov.degree == d) & (cov.sigma == "global") & (cov.role == "paper")].iloc[0]
        r6, b6 = rg(d, "loo", INNER), rg(d, "spatial", INNER)
        r, rb = rg(d, "loo", LEVEL), rg(d, "spatial", LEVEL)
        z = zm[f"degree_{d}"]
        rows.append(
            f"{d} & {a.a_km:.1f} [{a.a_lo:.1f}, {a.a_hi:.1f}] & {a.b_km:.1f} "
            f"[{a.b_lo:.1f}, {a.b_hi:.1f}] & {a.azimuth_deg:.0f} & {_pct(c1.observed)} & "
            f"{z['q68_sigma']:.2f} & {_pct(r6.observed)} [{_pct(r6.lo)}, {_pct(r6.hi)}] & "
            f"{_pct(b6.observed)} & "
            f"{z['q95_sigma']:.2f} & {_pct(r.observed)} [{_pct(r.lo)}, {_pct(r.hi)}] & "
            f"{_pct(rb.observed)} & {z['n_zones']} \\\\"
        )
    cap = (
        "The conformal 68\\,\\% and 95\\,\\% regions by polynomial order. $a$, $b$: semi-axes "
        "(km) of the 1$\\sigma$ ellipse of the full fit with 95\\,\\% pairs-bootstrap "
        "intervals; Az: azimuth of the major axis (degrees from north); 1$\\sigma$: leave-one-out "
        "coverage of the 1$\\sigma$ ellipse (global $\\Sigma$; 39.3\\,\\% expected under "
        "normality). Coverage: \\% of held-out cities inside the conformal region (radius $q$ in "
        "$\\sigma$ units, zone $\\Sigma$; Wilson 95\\,\\% interval), expected $\\geq$68\\,\\% "
        "and $\\geq$95\\,\\%; LOO and spatial blocks. Zones: nodes of Ptolemy's grid inside the "
        "hull of the 98."
    )
    return _tab(
        "rrrrrrrrrrrr",
        "Order & $a$ (km) & $b$ (km) & Az & 1$\\sigma$ LOO & $q_{68}$ & 68\\,\\% LOO & "
        "68\\,\\% blocks & $q_{95}$ & 95\\,\\% LOO & 95\\,\\% blocks & Zones",
        rows,
        cap,
        "tab:s-ellipse-orders",
    )


def table_coverage(cov: pd.DataFrame, reg: pd.DataFrame, zm: dict) -> str:
    """Table 2: leave-one-out and spatial-block coverage of the regions (order 1, the 98)."""

    def r_(split, region, level=LEVEL):
        return reg[(reg.degree == 1) & (reg.split == split) & (reg.region == region)
                   & np.isclose(reg.level, level)].iloc[0]  # fmt: skip

    def c_(sigma, role="paper"):
        return cov[(cov.degree == 1) & (cov.sigma == sigma) & (cov.role == role)].iloc[0]

    def ci(x):
        return f"{_pct(x.observed)} [{_pct(x.lo)}, {_pct(x.hi)}]"

    g95 = float(np.sqrt(stats.chi2.ppf(0.95, 2)))
    one = 100 * (1 - np.exp(-0.5))
    rows = [
        f"1$\\sigma$ ellipse, global $\\Sigma$ (normality check) & 1 & {one:.1f} & "
        f"{ci(c_('global'))} & {_pct(c_('spatial').observed)} \\\\",
        f"\\textbf{{68\\,\\% conformal region, zone $\\Sigma$}} & "
        f"{zm['degree_1']['q68_sigma']:.2f} & $\\geq$68.0 & "
        f"{ci(r_('loo', 'conformal_local', INNER))} & "
        f"{_pct(r_('spatial', 'conformal_local', INNER).observed)} \\\\",
        f"\\textbf{{95\\,\\% conformal region, zone $\\Sigma$}} & "
        f"{zm['degree_1']['q95_sigma']:.2f} & $\\geq$95.0 & {ci(r_('loo', 'conformal_local'))} & "
        f"{_pct(r_('spatial', 'conformal_local').observed)} \\\\",
        f"95\\,\\% conformal region, global $\\Sigma$ & "
        f"{r_('loo', 'conformal_global').radius:.2f} & "
        f"$\\geq$95.0 & {ci(r_('loo', 'conformal_global'))} & "
        f"{_pct(r_('spatial', 'conformal_global').observed)} \\\\",
        f"95\\,\\% Gaussian ellipse ($\\chi^2_2$) & {g95:.2f} & 95.0 & "
        f"{ci(r_('loo', 'gaussian'))} & "
        f"{_pct(r_('spatial', 'gaussian').observed)} \\\\",
        f"95\\,\\% conformal circle & "
        f"{r_('loo', 'conformal_circle').radius:.0f} km & $\\geq$95.0 & "
        f"{ci(r_('loo', 'conformal_circle'))} & "
        f"{_pct(r_('spatial', 'conformal_circle').observed)} \\\\",
        f"3$\\sigma$ ellipse, global $\\Sigma$ (tail check) & 3 & {100 * (1 - np.exp(-4.5)):.1f} & "
        f"{ci(c_('global', 'tail'))} & -- \\\\",
    ]
    cap = (
        "Coverage of the regions of the order-1 map on the 98 cities: percentage of held-out "
        "cities whose real site falls inside the region of their own prediction (Wilson 95\\,\\% "
        "interval). Radius in $\\sigma$ units (Mahalanobis) or km. Expected: 39.3\\,\\% for the "
        "1$\\sigma$ ellipse of a bivariate normal error, at least the nominal level for a "
        "conformal region. LOO: leave-one-out; blocks: 10 spatial blocks held out in turn. The "
        "regions used in the paper and in the calculator are in bold; the 1$\\sigma$ ellipse and "
        "the Gaussian 95\\,\\% ellipse are shown for comparison."
    )
    return _tab("lrrrr", "Region & Radius & Expected (\\%) & LOO (\\%) & Blocks (\\%)", rows, cap,
                "tab:coverage")  # fmt: skip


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
        n[f"Qnf{w}"] = f"{z['q95_sigma']:.2f}"
        r5 = reg[(reg.degree == deg) & (reg.split == "loo") & (reg.region == "conformal_local")
                 & np.isclose(reg.level, LEVEL)].iloc[0]  # fmt: skip
        n[f"CovNinetyFive{w}"] = _pct(r5.observed)
        g5 = reg[(reg.degree == deg) & (reg.split == "loo") & (reg.region == "gaussian")
                 & np.isclose(reg.level, LEVEL)].iloc[0]  # fmt: skip
        n[f"CovGaussNinetyFive{w}"] = _pct(g5.observed)
        r6 = reg[(reg.degree == deg) & (reg.split == "loo") & (reg.region == "conformal_local")
                 & np.isclose(reg.level, INNER)].iloc[0]  # fmt: skip
        n[f"QSixtyEight{w}"] = f"{z['q68_sigma']:.2f}"
        n[f"CovSixtyEight{w}"] = _pct(r6.observed)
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
    g95 = float(np.sqrt(stats.chi2.ppf(0.95, 2)))
    z1 = zm["degree_1"]
    n["NOutNinetyFive"] = str(len(z1["outside_95"]))
    n["OutNinetyFive"] = ", ".join(c.title() for c in z1["outside_95"])
    n["GaussK"] = f"{g95:.3f}"

    def sel(split, region, level=LEVEL):
        return reg[(reg.degree == 1) & (reg.split == split) & (reg.region == region)
                   & np.isclose(reg.level, level)].iloc[0]  # fmt: skip

    n["CovNinetyFiveBlocks"] = _pct(sel("spatial", "conformal_local").observed)
    n["CovGaussNinetyFiveBlocks"] = _pct(sel("spatial", "gaussian").observed)
    n["QnfGlobal"] = f"{sel('loo', 'conformal_global').radius:.2f}"
    n["QnfLocalMedian"] = f"{sel('loo', 'conformal_local').radius:.2f}"
    n["CircleRadiusNf"] = f"{sel('loo', 'conformal_circle').radius:.0f}"
    n["AreaRatioLocal"] = f"{(z1['q95_sigma'] / g95) ** 2:.2f}"
    n["AxisANf"] = f"{z1['q95_sigma'] * a1.a_km:.0f}"
    n["AxisBNf"] = f"{z1['q95_sigma'] * a1.b_km:.0f}"
    n["AxisAGauss"], n["AxisBGauss"] = f"{g95 * a1.a_km:.0f}", f"{g95 * a1.b_km:.0f}"
    one = cov[(cov.degree == 1) & (cov.role == "paper")].set_index("sigma")
    n["CovOneLocal"] = _pct(one.loc["local", "observed"])
    n["CovOneBlocks"] = _pct(one.loc["spatial", "observed"])
    n["NCovOne"] = str(int(one.loc["global", "n_in"]))
    s68 = sel("spatial", "conformal_local", INNER)
    l68 = sel("loo", "conformal_local", INNER)
    q68 = z1["q68_sigma"]
    g68 = float(np.sqrt(stats.chi2.ppf(INNER, 2)))
    n["CovSixtyEightBlocks"] = _pct(s68.observed)
    n["CovSixtyEightLo"], n["CovSixtyEightHi"] = _pct(l68.lo), _pct(l68.hi)
    n["NCovSixtyEight"] = str(int(l68.n_in))
    n["NCovSixtyEightBlocks"] = str(int(s68.n_in))
    n["GaussSixtyEightK"] = f"{g68:.2f}"
    n["PSixtyEight"] = f"{np.exp(-0.5 * q68**2):.2f}"
    n["AreaRatioSixtyEight"] = f"{q68**2:.1f}"
    n["NOutSixtyEight"] = str(len(z1["outside_68"]))
    n["AxisASixtyEight"] = f"{q68 * a1.a_km:.0f}"
    n["AxisBSixtyEight"] = f"{q68 * a1.b_km:.0f}"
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
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    files = {
        "Table_1_orders.tex": table_orders(d["table"], d["nested"]),
        "Table_2_coverage.tex": table_coverage(d["cov"], d["reg"], d["zones"]),
        "Table_S4_ellipse_orders.tex": table_ellipse(d["axes"], d["cov"], d["reg"], d["zones"]),
        "Table_S9_assumptions.tex": table_assumptions(d["tests"]),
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
