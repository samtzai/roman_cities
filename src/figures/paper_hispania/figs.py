"""Drawing functions of the Hispania paper figures (journal artwork, ``paper`` style)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy import stats

from src.figures.basemap import OI, _save, draw_basemap, new_figure, project
from src.figures.style import current
from src.paper.core import poly_terms

MM = 1 / 25.4
C_1S, C_1S_EDGE = OI["orange"], "#7a4a00"
C_90, C_90_EDGE = OI["sky"], OI["blue"] if "blue" in OI else "#0072B2"
C_OUT = OI["vermillion"] if "vermillion" in OI else "#D55E00"
LONS, LATS = np.arange(2, 22), np.arange(35, 47)

SIZES = {  # (width, height) in inches at final size; files are cropped to the white margin
    "Figure_3_orders": (183 * MM, 183 * MM * 0.36),
    "Figure_4_diagnostics": (183 * MM, 183 * MM * 0.62),
    "Figure_5_spatial": (183 * MM, 183 * MM * 0.42),
    "Figure_6_ellipse_zones": (183 * MM, 183 * MM * 0.50),
    "Figure_7_zones_orders": (183 * MM, 183 * MM * 0.40),
    "Figure_S1_influence": (183 * MM, 183 * MM * 0.36),
    "Figure_S2_lisa": (183 * MM, 183 * MM * 0.42),
    "Figure_S3_calibration": (88 * MM, 88 * MM * 0.80),
    "Figure_S4_tails": (88 * MM, 88 * MM * 0.80),
}


def _label(ax, letter):
    ax.text(
        0.0,
        1.0,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=current().font_pt + 1,
        fontweight="bold",
    )


def ellipse_ring(lat, lon, cov, k, m=120):
    """Projected (x, y) of the k-sigma ellipse of ``cov`` (east, north km) centred at lat, lon."""
    w, v = np.linalg.eigh(np.asarray(cov, float))
    t = np.linspace(0, 2 * np.pi, m)
    ring = (v * (k * np.sqrt(w))) @ np.vstack([np.cos(t), np.sin(t)])
    return project(lon + ring[0] / (111.32 * np.cos(np.radians(lat))), lat + ring[1] / 110.57)


def draw_ptolemy_grid(ax, beta, degree, lw=0.3):
    for lo in LONS:
        la = np.linspace(34, 47, 200)
        m = poly_terms(np.full(200, lo), la, degree) @ beta
        ax.plot(*project(m[:, 1], m[:, 0]), color="#8a8a8a", lw=lw, zorder=2)
    for la in LATS:
        lo = np.linspace(1, 23, 300)
        m = poly_terms(lo, np.full(300, la), degree) @ beta
        ax.plot(*project(m[:, 1], m[:, 0]), color="#8a8a8a", lw=lw, zorder=2)


def fit_beta(places, degree):
    xd = poly_terms(places.Ptolemy_Lon, places.Ptolemy_Lat, degree)
    return np.linalg.lstsq(xd, places[["Modern_Lat", "Modern_Lon"]].to_numpy(float), rcond=None)[0]


def fig_orders(bm, places, preds, table, out):
    """Fig. 3: the map of each order (Ptolemy's graticule) and its leave-one-out errors."""
    fig = new_figure("Figure_3_orders")
    axs = fig.subplots(1, 3)
    tx, ty = project(places.Modern_Lon.to_numpy(), places.Modern_Lat.to_numpy())
    for ax, d, letter in zip(axs, (1, 2, 3), "abc", strict=True):
        draw_basemap(ax, bm, rivers=False, graticule=False, scalebar=d == 1, labels=False)
        draw_ptolemy_grid(ax, fit_beta(places, d), d)
        pr = preds[(preds.degree == d) & (preds.split == "loo")].set_index("City").loc[places.City]
        px, py = project(pr.pred_lon.to_numpy(), pr.pred_lat.to_numpy())
        for a, b, c, e in zip(px, py, tx, ty, strict=True):
            ax.plot([a, c], [b, e], color=C_OUT, lw=0.35, zorder=3)
        ax.scatter(tx, ty, s=2.5, c="#222", lw=0, zorder=4)
        row = table[table.degree == d].iloc[0]
        ax.text(
            0.98,
            0.98,
            f"order {d}\nLOO MAE {row.loo_mae_km:.1f} km\nBIC {row.bic_joint:.1f}",
            transform=ax.transAxes,
            fontsize=current().font_pt - 0.5,
            va="top",
            ha="right",
            bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1.2},
        )
        _label(ax, letter)
    return _save(fig, out, "Figure_3_orders")


def fig_diagnostics(diag, infl, out):
    """Fig. 4: residual diagnostics of the order-1 map."""
    fig = new_figure("Figure_4_diagnostics")
    axs = fig.subplots(2, 2)
    a = axs[0, 0]
    for k, c, mk in (("lon", OI["green"], "o"), ("lat", OI["orange"], "s")):
        a.scatter(
            diag[f"fitted_{k}"] - diag[f"fitted_{k}"].mean(),
            diag[f"student_{k}"],
            s=5,
            c=c,
            marker=mk,
            lw=0,
            label=f"{k}",
            alpha=0.85,
        )
    a.axhline(0, color="#999", lw=0.5)
    for h in (-2, 2):
        a.axhline(h, color="#bbb", lw=0.4, ls="--")
    a.set_xlabel("fitted value − mean (°)")
    a.set_ylabel("studentised residual")
    a.legend(frameon=False, loc="upper right")
    _label(a, "a")
    a = axs[0, 1]
    for k, c, mk in (("lon", OI["green"], "o"), ("lat", OI["orange"], "s")):
        (osm, osr), _ = stats.probplot(diag[f"student_{k}"], dist="norm")
        a.scatter(osm, osr, s=5, c=c, marker=mk, lw=0, label=k, alpha=0.85)
    lim = [-3, 3]
    a.plot(lim, lim, color="#666", lw=0.6)
    a.set_xlabel("normal quantile")
    a.set_ylabel("studentised residual")
    a.legend(frameon=False, loc="upper left")
    _label(a, "b")
    a = axs[1, 0]
    m2 = np.sort(diag.mahal2.to_numpy())
    q = stats.chi2.ppf((np.arange(1, len(m2) + 1) - 0.5) / len(m2), 2)
    a.scatter(q, m2, s=5, c="#222", lw=0)
    a.plot([0, q.max()], [0, q.max()], color="#666", lw=0.6)
    a.set_xlabel("χ²₂ quantile")
    a.set_ylabel("squared Mahalanobis distance")
    _label(a, "c")
    a = axs[1, 1]
    cmax = np.maximum(infl.cooks_lat, infl.cooks_lon)
    a.scatter(infl.leverage, cmax, s=6, c=np.where(infl.influential, C_OUT, "#222"), lw=0)
    n = len(infl)
    a.axhline(4 / n, color=C_OUT, lw=0.5, ls="--")
    a.axvline(2 * 3 / n, color="#999", lw=0.5, ls="--")
    for _, r in infl[infl.influential].iterrows():
        a.annotate(
            r.City.title(),
            (r.leverage, max(r.cooks_lat, r.cooks_lon)),
            fontsize=4.5,
            xytext=(2, 1),
            textcoords="offset points",
        )
    a.set_xlabel("leverage h")
    a.set_ylabel("Cook's distance (max of lat, lon)")
    _label(a, "d")
    return _save(fig, out, "Figure_4_diagnostics")


def fig_spatial(bm, places, cities1, vg, sp_metrics, out):
    """Fig. 5: leave-one-out residual vectors on the map and their semivariogram."""
    fig = new_figure("Figure_5_spatial")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.25, 1])
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    draw_basemap(a, bm, rivers=False, graticule=False, labels=False)
    c = cities1.set_index("City").loc[places.City]
    tx, ty = project(places.Modern_Lon.to_numpy(), places.Modern_Lat.to_numpy())
    # arrow from the prediction to the true site = the residual vector (km ~ map units)
    a.quiver(
        tx - c.east_km.to_numpy(),
        ty - c.north_km.to_numpy(),
        c.east_km,
        c.north_km,
        angles="xy",
        scale_units="xy",
        scale=1,
        width=0.0025,
        color=C_OUT,
        zorder=4,
    )
    a.scatter(tx, ty, s=2.5, c="#222", lw=0, zorder=5)
    _label(a, "a")
    b.scatter(vg.h_km, vg.gamma_km2 / 1000, s=np.clip(vg.pairs, 8, 60) / 3, c="#222", zorder=3)
    f = sp_metrics["variogram_fit"]
    h = np.linspace(0, vg.hi_km.max(), 200)
    g = f["nugget_km2"] + f["partial_sill_km2"] * (1 - np.exp(-h / f["range_km"]))
    b.plot(h, g / 1000, color=OI["sky"], lw=1.0, label=f"exponential, range {f['range_km']:.0f} km")
    b.set_xlabel("distance between cities (km)")
    b.set_ylabel("semivariance (10³ km²)")
    b.set_ylim(0, None)
    b.legend(frameon=False, loc="lower right")
    _label(b, "b")
    return _save(fig, out, "Figure_5_spatial")


def draw_zones(ax, bm, places, zones, cities, degree, cov_label=True):
    zd = zones[(zones.degree == degree) & zones.inside]
    draw_basemap(ax, bm, rivers=False, graticule=False, labels=False)
    draw_ptolemy_grid(ax, fit_beta(places, degree), degree, lw=0.25)
    for _, z in zd.iterrows():
        s = np.array([[z.s_ee, z.s_en], [z.s_en, z.s_nn]])
        ax.fill(
            *ellipse_ring(z.lat, z.lon, s, z.q95),
            fc=C_90,
            alpha=0.2,
            ec=C_90_EDGE,
            lw=0.5,
            zorder=3,
        )
        ax.fill(
            *ellipse_ring(z.lat, z.lon, s, z.q68),
            fc=C_1S,
            alpha=0.4,
            ec=C_1S_EDGE,
            lw=0.5,
            zorder=3.5,
        )
        ax.scatter(*project([z.lon], [z.lat]), s=4, c="k", marker="+", lw=0.4, zorder=4)
    c = cities[cities.degree == degree].set_index("City").loc[places.City]
    tx, ty = project(places.Modern_Lon.to_numpy(), places.Modern_Lat.to_numpy())
    out = ~c.inside_95.to_numpy()
    ax.scatter(tx[~out], ty[~out], s=4, c="#222", ec="white", lw=0.2, zorder=6)
    ax.scatter(tx[out], ty[out], s=7, c=C_OUT, ec="k", lw=0.3, zorder=6)
    return zd, out


def fig_zones(bm, places, zones, cities, out):
    """Fig. 3: 68 % and 95 % conformal regions at the nodes of Ptolemy's grid (order 1)."""
    fig = new_figure("Figure_6_ellipse_zones")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1])
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    zd, out_ = draw_zones(a, bm, places, zones, cities, 1)
    q = float(zd.q95.iloc[0])
    q68 = float(zd.q68.iloc[0])
    a.legend(
        handles=[
            Line2D(
                [],
                [],
                color=C_1S_EDGE,
                lw=4,
                alpha=0.5,
                label=f"68 % conformal region ({q68:.2f}σ)",
            ),
            Line2D(
                [], [], color=C_90_EDGE, lw=4, alpha=0.3, label=f"95 % conformal region ({q:.2f}σ)"
            ),
            Line2D([], [], color="#8a8a8a", lw=0.6, label="Ptolemy's graticule (order-1 map)"),
            Line2D([], [], ls="", marker="o", ms=2.5, mfc="#222", mec="w", label="98 cities"),
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                ms=3,
                mfc=C_OUT,
                mec="k",
                label=f"outside their 95 % region ({int(out_.sum())})",
            ),
        ],
        loc="lower right",
        fontsize=current().font_pt - 1.5,
        framealpha=0.9,
    )
    _label(a, "a")
    c = cities[cities.degree == 1]
    r = c[["east_km", "north_km"]].to_numpy()
    s_g = r.T @ r / len(r)
    o = ~c.inside_95.to_numpy()
    b.axhline(0, color="#bbb", lw=0.4)
    b.axvline(0, color="#bbb", lw=0.4)
    b.scatter(r[:, 0], r[:, 1], s=5, c=np.where(o, C_OUT, "#222"), lw=0, zorder=3)
    w, v = np.linalg.eigh(s_g)
    t = np.linspace(0, 2 * np.pi, 200)
    g95 = float(np.sqrt(stats.chi2.ppf(0.95, 2)))
    for k, col, ls, lab in (
        (1.0, "#777777", ":", "1σ ellipse (global Σ)"),
        (q68, C_1S_EDGE, "-", f"{q68:.2f}σ: 68 % conformal radius"),
        (q, C_90_EDGE, "-", f"{q:.2f}σ: 95 % conformal radius"),
        (g95, C_90_EDGE, "--", f"{g95:.2f}σ: Gaussian 95 % ellipse"),
    ):
        ring = (v * (k * np.sqrt(w))) @ np.vstack([np.cos(t), np.sin(t)])
        b.plot(ring[0], ring[1], color=col, lw=1.0 if ls == "-" else 0.7, ls=ls, label=lab)
    b.set_aspect("equal")
    b.set_xlim(-260, 260)
    b.set_ylim(-260, 260)
    b.set_xlabel("east residual (km)")
    b.set_ylabel("north residual (km)")
    b.legend(frameon=False, loc="lower left", fontsize=current().font_pt - 1.5)
    _label(b, "b")
    return _save(fig, out, "Figure_6_ellipse_zones")


def fig_zones_orders(bm, places, zones, cities, out):
    """Fig. 7: the zone maps of the order-2 and order-3 maps."""
    fig = new_figure("Figure_7_zones_orders")
    axs = fig.subplots(1, 2)
    for ax, d, letter in zip(axs, (2, 3), "ab", strict=True):
        zd, o = draw_zones(ax, bm, places, zones, cities, d)
        ax.text(
            0.98,
            0.98,
            f"order {d}: {len(zd)} zones, 95 % = {zd.q95.iloc[0]:.2f}σ,\n"
            f"{int(o.sum())} cities outside",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=current().font_pt - 1,
            bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.2},
        )
        _label(ax, letter)
    return _save(fig, out, "Figure_7_zones_orders")


def fig_influence(coefs, out):
    """Fig. S1: OLS, HC3, bootstrap and robust estimates of the six coefficients."""
    fig = new_figure("Figure_S1_influence")
    axs = fig.subplots(1, 2)
    for ax, k, letter in zip(axs, ("lat", "lon"), "ab", strict=True):
        c = coefs[(coefs.coord == k) & (coefs.term != "intercept")].reset_index(drop=True)
        for j, r in c.iterrows():
            ax.errorbar(
                [r.ols],
                [j],
                xerr=[[1.96 * r.hc3_se], [1.96 * r.hc3_se]],
                fmt="o",
                color="#222",
                ms=3,
                lw=0.8,
                capsize=2,
            )
            ax.plot([r.boot_lo, r.boot_hi], [j + 0.15] * 2, color=OI["sky"], lw=1.2)
            ax.scatter([r.huber], [j - 0.15], marker="s", s=10, c=OI["green"], zorder=3)
            ax.scatter([r.tukey], [j - 0.15], marker="^", s=10, c=OI["orange"], zorder=3)
        ax.set_yticks(range(len(c)), [f"{k} ~ {t}" for t in c.term])
        ax.set_ylim(-0.6, len(c) - 0.4)
        ax.set_xlabel("coefficient (° per Ptolemaic °)")
        _label(ax, letter)
    axs[1].legend(
        handles=[
            Line2D([], [], marker="o", color="#222", label="OLS ± 1.96 HC3 s.e."),
            Line2D([], [], color=OI["sky"], lw=1.2, label="pairs bootstrap 95 %"),
            Line2D([], [], ls="", marker="s", color=OI["green"], label="Huber"),
            Line2D([], [], ls="", marker="^", color=OI["orange"], label="Tukey"),
        ],
        frameon=False,
        loc="best",
        fontsize=current().font_pt - 1.5,
    )
    return _save(fig, out, "Figure_S1_influence")


def fig_lisa(bm, places, lisa, out):
    """Fig. S2: local Moran's I of the residuals (raw p < 0.05; none survives FDR)."""
    fig = new_figure("Figure_S2_lisa")
    axs = fig.subplots(1, 2)
    tx, ty = project(places.Modern_Lon.to_numpy(), places.Modern_Lat.to_numpy())
    li = lisa.set_index("City").loc[places.City]
    cols = {
        1: OI["vermillion"] if "vermillion" in OI else "#D55E00",
        2: OI["sky"],
        3: "#0072B2",
        4: OI["orange"],
    }
    names = {1: "high-high", 2: "low-high", 3: "low-low", 4: "high-low"}
    for ax, k, letter in zip(axs, ("lon", "lat"), "ab", strict=True):
        draw_basemap(ax, bm, rivers=False, graticule=False, labels=False, scalebar=k == "lon")
        sig = li[f"p_{k}"].to_numpy() < 0.05
        ax.scatter(tx[~sig], ty[~sig], s=3, c="#bbb", lw=0, zorder=4)
        for qd, col in cols.items():
            m = sig & (li[f"quad_{k}"].to_numpy() == qd)
            ax.scatter(tx[m], ty[m], s=9, c=col, ec="k", lw=0.2, zorder=5, label=names[qd])
        ax.text(
            0.02,
            0.02,
            f"{k} residual: {int(sig.sum())} cities p < 0.05,\n"
            f"{int((li[f'q_{k}'] < 0.05).sum())} after FDR",
            transform=ax.transAxes,
            fontsize=current().font_pt - 1,
        )
        _label(ax, letter)
    axs[1].legend(frameon=False, loc="lower right", fontsize=current().font_pt - 1.5)
    return _save(fig, out, "Figure_S2_lisa")


def fig_calibration(cov, ell_city, out):
    """Fig. 4: calibration of the 68 % and 95 % regions and of the 1σ ellipse (order 1, LOO)."""
    fig = new_figure("Figure_S3_calibration")
    ax = fig.add_subplot()
    c = cov[(cov.degree == 1) & (cov.split == "loo")]
    d = ell_city[ell_city.degree == 1].d_global.to_numpy()
    k = np.linspace(0.05, 3.5, 300)  # kσ Gaussian ellipse: nominal 1 - exp(-k²/2)
    ax.plot(1 - np.exp(-0.5 * k * k), [(d <= x).mean() for x in k], color=OI["orange"], lw=0.9,
            label="Gaussian kσ ellipse (global Σ)")  # fmt: skip
    for reg, col, lab in (
        ("conformal_local", "#0072B2", "conformal region (zone Σ)"),
        ("conformal_circle", OI["green"], "conformal circle"),
    ):
        r = c[c.region == reg].sort_values("level")
        ax.plot(r.level, r.observed, color=col, lw=0.9, label=lab)
    ax.plot([0, 1], [0, 1], color="#666", lw=0.5, ls="--")
    one = 1 - np.exp(-0.5)
    ax.scatter([one], [(d <= 1).mean()], s=14, c=OI["orange"], ec="k", lw=0.4, zorder=5)
    ax.annotate("1σ", (one, (d <= 1).mean()), xytext=(4, -8), textcoords="offset points",
                fontsize=current().font_pt - 1)  # fmt: skip
    r68 = c[(c.region == "conformal_local") & np.isclose(c.level, 0.68)]
    ax.scatter([0.68], r68.observed, s=14, c="#0072B2", ec="k", lw=0.4, zorder=5)
    ax.annotate("68 %", (0.68, float(r68.observed.iloc[0])), xytext=(-22, 4),
                textcoords="offset points", fontsize=current().font_pt - 1)  # fmt: skip
    r95 = c[(c.region == "conformal_local") & np.isclose(c.level, 0.95)]
    g95 = c[(c.region == "gaussian") & np.isclose(c.level, 0.95)]
    ax.scatter([0.95], r95.observed, s=14, c="#0072B2", ec="k", lw=0.4, zorder=5)
    ax.scatter([0.95], g95.observed, s=14, c=OI["orange"], ec="k", lw=0.4, zorder=5, marker="s")
    ax.annotate("95 %", (0.95, float(r95.observed.iloc[0])), xytext=(-22, 4),
                textcoords="offset points", fontsize=current().font_pt - 1)  # fmt: skip
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.2, 1.0)
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("observed leave-one-out coverage")
    ax.legend(frameon=False, loc="upper left", fontsize=current().font_pt - 1)
    return _save(fig, out, "Figure_S3_calibration")


def fig_tails(ell_city, out):
    """Fig. S4: observed vs Gaussian coverage of the kσ ellipse (order 1, LOO): tail check."""
    fig = new_figure("Figure_S4_tails")
    ax = fig.add_subplot()
    d = ell_city[ell_city.degree == 1].d_global.to_numpy()
    k = np.linspace(0, 4.5, 200)
    ax.plot(k, [(d <= x).mean() for x in k], color="#222", lw=0.9, label="observed (98, LOO)")
    ax.plot(k, 1 - np.exp(-0.5 * k * k), color=OI["orange"], lw=0.9, ls="--", label="Gaussian")
    for x in (1, 3):
        ax.axvline(x, color="#bbb", lw=0.4)
    ax.set_xlabel("k (ellipse kσ)")
    ax.set_ylabel("fraction of cities inside")
    ax.legend(frameon=False, loc="lower right", fontsize=current().font_pt - 1)
    return _save(fig, out, "Figure_S4_tails")


def read_all(root: str) -> dict:
    import json
    from pathlib import Path

    r = Path(root)
    return {
        "places": pd.read_csv(r / "data/places98.csv"),
        "preds": pd.read_csv(r / "poly_compare/predictions.csv"),
        "table": pd.read_csv(r / "poly_compare/table.csv"),
        "diag": pd.read_csv(r / "assumptions/diagnostics.csv"),
        "infl": pd.read_csv(r / "influence/per_city.csv"),
        "coefs": pd.read_csv(r / "influence/coefficients.csv"),
        "vg": pd.read_csv(r / "spatial/variogram.csv"),
        "lisa": pd.read_csv(r / "spatial/lisa.csv"),
        "sp_metrics": json.loads((r / "spatial/metrics.json").read_text()),
        "zones": pd.read_csv(r / "ellipse_maps/zones.csv"),
        "cities": pd.read_csv(r / "ellipse_maps/cities.csv"),
        "cov": pd.read_csv(r / "regions/coverage.csv"),
        "ell_city": pd.read_csv(r / "ellipses/per_city.csv"),
    }


__all__ = ["SIZES", "plt"]
