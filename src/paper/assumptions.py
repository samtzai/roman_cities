"""
Stage ``paper_assumptions``: the regression assumptions of the order-1 map, tested on the 98.

Families (Holm within each family, ``paper.alpha``): linearity (Rainbow, Harvey-Collier, RESET
with powers ``paper.assumptions.reset_powers``), normality (Shapiro-Wilk, Jarque-Bera per
equation; Mardia skewness and kurtosis and Henze-Zirkler on the residual pair), homoscedasticity
(Breusch-Pagan, White, Goldfeld-Quandt ordered by the fitted value), independence of the errors
(Ljung-Box at ``ljungbox_lags`` and the runs test, with the residuals ordered by catalogue, by
longitude and by latitude; Durbin-Watson reported) and multicollinearity (VIF and condition
number, no test). Spatial independence is ``paper_spatial``; influence and robustness are
``paper_influence``. The diagnostics behind Fig. 4 are written to ``diagnostics.csv``.

    python3 -m src.paper.assumptions --data outputs/paper/data/places98.csv \\
        --output-dir outputs/paper/assumptions
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.paper.core import holm, poly_terms
from src.utils.io import write_json
from src.utils.params import load_params

COORDS = (("lon", "Modern_Lon"), ("lat", "Modern_Lat"))


def mardia(e: np.ndarray) -> dict:
    """Mardia's multivariate skewness and kurtosis tests of the rows of ``e``."""
    n, p = e.shape
    z = e - e.mean(0)
    d = z @ np.linalg.inv(np.cov(z.T, bias=True)) @ z.T
    b1 = (d**3).sum() / n**2
    b2 = (np.diag(d) ** 2).mean()
    skew_stat = n * b1 / 6
    kurt_z = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    return {
        "skew_stat": float(skew_stat),
        "skew_p": float(stats.chi2.sf(skew_stat, p * (p + 1) * (p + 2) / 6)),
        "kurt_b2": float(b2),
        "kurt_z": float(kurt_z),
        "kurt_p": float(2 * stats.norm.sf(abs(kurt_z))),
    }


def ordering(df: pd.DataFrame, name: str) -> np.ndarray:
    if name == "catalogue":
        return np.argsort(df.catalogue_id.to_numpy(str), kind="stable")
    if name == "lon":
        return np.argsort(df.Modern_Lon.to_numpy(), kind="stable")
    if name == "lat":
        return np.argsort(df.Modern_Lat.to_numpy(), kind="stable")
    raise ValueError(name)


def run_assumptions(df: pd.DataFrame, cfg: dict, alpha: float, degree: int = 1):
    import pingouin as pg
    import statsmodels.api as sm
    from statsmodels.sandbox.stats.runs import runstest_1samp
    from statsmodels.stats import diagnostic as dg
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    from statsmodels.stats.stattools import durbin_watson

    xd = poly_terms(df.Ptolemy_Lon, df.Ptolemy_Lat, degree)
    rows: list[dict] = []
    extra: dict = {"dw": {}, "vif": {}, "skew": {}, "excess_kurtosis": {}}
    diag = pd.DataFrame({"City": df.City})
    resid = {}

    def add(family, test, coord, stat, p):
        rows.append(
            {
                "family": family,
                "test": test,
                "coord": coord,
                "stat": float(stat),
                "p": float(p) if p is not None else np.nan,
            }
        )

    for k, col in COORDS:
        y = df[col].to_numpy(float)
        m = sm.OLS(y, xd).fit()
        e = m.resid
        resid[k] = e
        infl = m.get_influence()
        diag[f"fitted_{k}"] = m.fittedvalues
        diag[f"resid_{k}"] = e
        diag[f"student_{k}"] = infl.resid_studentized_external
        diag[f"cooks_{k}"] = infl.cooks_distance[0]
        diag["leverage"] = infl.hat_matrix_diag
        # linearity
        f, pv = dg.linear_rainbow(m)
        add("linearity", "Rainbow", k, f, pv)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hc = dg.linear_harvey_collier(m)
            add("linearity", "Harvey-Collier", k, hc.statistic, hc.pvalue)
        except (ValueError, np.linalg.LinAlgError):  # pragma: no cover - degenerate designs
            add("linearity", "Harvey-Collier", k, np.nan, np.nan)
        for pw in cfg["reset_powers"]:
            r = dg.linear_reset(m, power=int(pw), use_f=True)
            add("linearity", f"RESET (power {pw})", k, r.fvalue, r.pvalue)
        # normality
        s = stats.shapiro(e)
        add("normality", "Shapiro-Wilk", k, s.statistic, s.pvalue)
        jb = stats.jarque_bera(e)
        add("normality", "Jarque-Bera", k, jb.statistic, jb.pvalue)
        extra["skew"][k] = float(stats.skew(e))
        extra["excess_kurtosis"][k] = float(stats.kurtosis(e))
        # homoscedasticity
        bp = dg.het_breuschpagan(e, xd)
        add("homoscedasticity", "Breusch-Pagan", k, bp[0], bp[1])
        wh = dg.het_white(e, xd)
        add("homoscedasticity", "White", k, wh[0], wh[1])
        o = np.argsort(m.fittedvalues)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            gq = dg.het_goldfeldquandt(y[o], xd[o])
        add("homoscedasticity", "Goldfeld-Quandt", k, gq[0], gq[1])
        # independence (order of the residuals)
        extra["dw"][k] = {}
        for name in cfg["orders"]:
            eo = e[ordering(df, name)]
            extra["dw"][k][name] = float(durbin_watson(eo))
            lb = dg.acorr_ljungbox(eo, lags=list(cfg["ljungbox_lags"]))
            for lag, st, pv in zip(cfg["ljungbox_lags"], lb.lb_stat, lb.lb_pvalue, strict=True):
                add("independence", f"Ljung-Box lag {lag} ({name} order)", k, st, pv)
            z, pv = runstest_1samp(eo, cutoff="median", correction=True)
            add("independence", f"Runs test ({name} order)", k, z, pv)
        # multicollinearity
        extra["vif"][k] = [float(variance_inflation_factor(xd, i)) for i in range(1, xd.shape[1])]
    e2 = np.column_stack([resid["lat"], resid["lon"]])
    md = mardia(e2)
    add("normality", "Mardia skewness", "joint", md["skew_stat"], md["skew_p"])
    add("normality", "Mardia kurtosis", "joint", md["kurt_z"], md["kurt_p"])
    hz = pg.multivariate_normality(e2, alpha=alpha)
    add("normality", "Henze-Zirkler", "joint", hz.hz, hz.pval)
    z = e2 - e2.mean(0)
    diag["mahal2"] = np.einsum("ij,jk,ik->i", z, np.linalg.inv(np.cov(z.T)), z)
    extra["condition_number"] = float(np.linalg.cond(xd))
    extra["mardia"] = md
    extra["resid_corr"] = float(np.corrcoef(e2.T)[0, 1])
    table = pd.DataFrame(rows)
    table["p_holm"] = np.nan
    for _, g in table.groupby("family"):
        table.loc[g.index, "p_holm"] = holm(g.p.to_numpy())
    table["reject"] = table.p_holm < alpha
    return table, extra, diag


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--output-dir", default="outputs/paper/assumptions")
    args = ap.parse_args(argv)
    p = load_params()
    pp = p["paper"]
    df = pd.read_csv(args.data)
    table, extra, diag = run_assumptions(df, pp["assumptions"], pp["alpha"])
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "tests.csv", index=False)
    diag.to_csv(out / "diagnostics.csv", index=False)
    fam = table.groupby("family").reject.any().to_dict()
    write_json({"any_reject_by_family": fam, "n_tests": len(table), **extra}, out / "metrics.json")
    print(table[["family", "test", "coord", "p", "p_holm"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
