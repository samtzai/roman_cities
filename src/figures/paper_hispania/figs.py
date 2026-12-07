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
    "Figure_1_opening": (183 * MM, 183 * MM * 0.46),
    "Figure_2_orders": (183 * MM, 183 * MM * 0.31),
    "Figure_3_diagnostics": (183 * MM, 183 * MM * 0.62),
    "Figure_4_knowledge": (183 * MM, 183 * MM * 0.42),
    "Figure_5_spatial": (183 * MM, 183 * MM * 0.33),
    "Figure_S1_influence": (183 * MM, 183 * MM * 0.36),
    "Figure_S2_lisa": (183 * MM, 183 * MM * 0.42),
    "Figure_S3_tails": (88 * MM, 88 * MM * 0.80),
    "Figure_S4_zones_orders": (183 * MM, 183 * MM * 0.40),
}
PROV_COL = {"Baetica": OI["vermillion"] if "vermillion" in OI else "#D55E00",
            "Lusitania": OI["green"], "Tarraconensis": "#0072B2"}  # fmt: skip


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
    fig = new_figure("Figure_2_orders")
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.72], wspace=0.08)
    axs = [fig.add_subplot(gs[i]) for i in range(3)]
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
            f"order {d}\nLOO {row.loo_mae_km:.1f} km\nblocks {row.spatial_mae_km:.1f} km",
            transform=ax.transAxes,
            fontsize=current().font_pt - 0.5,
            va="top",
            ha="right",
            bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 1.2},
        )
        _label(ax, letter)
    d_ax = fig.add_subplot(gs[3])
    t = table.set_index("degree").loc[[1, 2, 3]]
    cols = (("loo_mae_km", "LOO", "#222"), ("kfold_mae_km", "10-fold", "#999"),
            ("spatial_mae_km", "spatial blocks", C_OUT))  # fmt: skip
    for j, (c, lab, col) in enumerate(cols):
        d_ax.bar(np.arange(3) + (j - 1) * 0.27, t[c], width=0.25, color=col, label=lab)
    d_ax.set_xticks(range(3), ["1", "2", "3"])
    d_ax.set_xlabel("order")
    d_ax.set_ylabel("mean error (km)")
    d_ax.set_ylim(55, None)
    d_ax.yaxis.set_label_position("right")
    d_ax.yaxis.tick_right()
    d_ax.legend(frameon=False, loc="upper left", fontsize=current().font_pt - 1.5)
    d_ax.spines[["top", "left"]].set_visible(False)
    _label(d_ax, "d")
    return _save(fig, out, "Figure_2_orders")


def fig_diagnostics(diag, infl, out):
    """Fig. 4: residual diagnostics of the order-1 map."""
    fig = new_figure("Figure_3_diagnostics")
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
    return _save(fig, out, "Figure_3_diagnostics")


def draw_zones(ax, bm, places, zones, cities, degree, cov_label=True):
    zd = zones[(zones.degree == degree) & zones.inside]
    draw_basemap(ax, bm, rivers=False, graticule=False, labels=False)
    draw_ptolemy_grid(ax, fit_beta(places, degree), degree, lw=0.25)
    for _, z in zd.iterrows():
        s = np.array([[z.s_ee, z.s_en], [z.s_en, z.s_nn]])
        ax.fill(
            *ellipse_ring(z.lat, z.lon, s, z.q90),
            fc=C_90,
            alpha=0.2,
            ec=C_90_EDGE,
            lw=0.5,
            zorder=3,
        )
        ax.fill(
            *ellipse_ring(z.lat, z.lon, s, 1.0),
            fc=C_1S,
            alpha=0.4,
            ec=C_1S_EDGE,
            lw=0.5,
            zorder=3.5,
        )
        ax.scatter(*project([z.lon], [z.lat]), s=4, c="k", marker="+", lw=0.4, zorder=4)
    c = cities[cities.degree == degree].set_index("City").loc[places.City]
    tx, ty = project(places.Modern_Lon.to_numpy(), places.Modern_Lat.to_numpy())
    out = ~c.inside_90.to_numpy()
    ax.scatter(tx[~out], ty[~out], s=4, c="#222", ec="white", lw=0.2, zorder=6)
    ax.scatter(tx[out], ty[out], s=7, c=C_OUT, ec="k", lw=0.3, zorder=6)
    return zd, out


def fig_zones_orders(bm, places, zones, cities, out):
    """Fig. 7: the zone maps of the order-2 and order-3 maps."""
    fig = new_figure("Figure_S4_zones_orders")
    axs = fig.subplots(1, 2)
    for ax, d, letter in zip(axs, (2, 3), "ab", strict=True):
        zd, o = draw_zones(ax, bm, places, zones, cities, d)
        ax.text(
            0.98,
            0.98,
            f"order {d}: {len(zd)} zones, 90 % = {zd.q90.iloc[0]:.2f}σ,\n"
            f"{int(o.sum())} cities outside",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=current().font_pt - 1,
            bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.2},
        )
        _label(ax, letter)
    return _save(fig, out, "Figure_S4_zones_orders")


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


def fig_tails(ell_city, out):
    """Fig. S4: observed vs Gaussian coverage of the kσ ellipse (order 1, LOO): tail check."""
    fig = new_figure("Figure_S3_tails")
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
    return _save(fig, out, "Figure_S3_tails")


def fig_opening(bm, places, out):
    """Fig. 1: Ptolemy's frame (his graticule, the modern coast mapped into it) and the modern map
    with his graticule warped by the fitted order-1 map."""
    import shapely
    from shapely.geometry import Polygon

    from src.figures.basemap import IBERIA_LONLAT, MAP_CRS, _tf
    from src.figures.clear import FAMOUS, halo, short_name

    fig = new_figure("Figure_1_opening")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.06)
    a, b = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    beta = fit_beta(places, 1)  # rows: 1, x, y; columns: lat, lon
    m = beta[1:, :].T  # [[dlat/dx, dlat/dy], [dlon/dx, dlon/dy]]
    minv = np.linalg.inv(m)
    # (a) Ptolemy's frame
    for lo in range(int(LONS.min()), int(LONS.max()) + 1):
        a.axvline(lo, color="#d0d0d0", lw=0.3 if lo % 5 else 0.6, zorder=1)
    for la in range(int(LATS.min()), int(LATS.max()) + 1):
        a.axhline(la, color="#d0d0d0", lw=0.3 if la % 5 else 0.6, zorder=1)
    ib = bm.land.intersection(shapely.transform(Polygon(IBERIA_LONLAT), lambda c: np.column_stack(
        project(c[:, 0], c[:, 1]))))  # fmt: skip
    inv = _tf(MAP_CRS, 4326)
    for poly in getattr(ib, "geoms", [ib]):
        if poly.geom_type != "Polygon" or poly.area < 2000:
            continue
        x, y = np.asarray(poly.exterior.xy)
        lon, lat = inv.transform(x * 1000, y * 1000)
        d = np.vstack([np.asarray(lat) - beta[0, 0], np.asarray(lon) - beta[0, 1]])
        xy = minv @ d
        a.plot(xy[0] + 10.0, xy[1] + 40.0, color="#7a7a7a", lw=0.5, ls="--", zorder=2)
    for prov, col in PROV_COL.items():
        q = places[places.province == prov]
        a.scatter(q.Ptolemy_Lon, q.Ptolemy_Lat, s=5, c=col, lw=0, zorder=3, label=prov)
    fam = places[places.City.isin(FAMOUS)]
    for _, r in fam.iterrows():
        a.annotate(short_name(r.City), (r.Ptolemy_Lon, r.Ptolemy_Lat), xytext=(2, 2),
                   textcoords="offset points", fontsize=current().font_pt - 1.5,
                   path_effects=halo(), zorder=4)  # fmt: skip
    a.set_aspect(1 / np.cos(np.radians(40)))
    a.set_xlim(places.Ptolemy_Lon.min() - 1.2, places.Ptolemy_Lon.max() + 1.2)
    a.set_ylim(places.Ptolemy_Lat.min() - 0.9, places.Ptolemy_Lat.max() + 0.9)
    a.set_xlabel("Ptolemy's longitude (°)")
    a.set_ylabel("Ptolemy's latitude (°)")
    a.legend(handles=[*a.get_legend_handles_labels()[0], Line2D([], [], color="#7a7a7a", lw=0.6,
             ls="--", label="modern coast, mapped back")], frameon=False, loc="lower right",
             fontsize=current().font_pt - 1.5)  # fmt: skip
    _label(a, "a")
    # (b) modern map with Ptolemy's graticule warped by the order-1 map
    draw_basemap(b, bm, rivers=False, graticule=False, labels=False)
    for lo in range(int(LONS.min()), int(LONS.max()) + 1):
        la = np.linspace(34, 47, 100)
        mm = poly_terms(np.full(100, lo), la, 1) @ beta
        b.plot(*project(mm[:, 1], mm[:, 0]), color="#8a8a8a", lw=0.25 if lo % 5 else 0.6, zorder=2)
    for la in range(int(LATS.min()), int(LATS.max()) + 1):
        lo = np.linspace(1, 23, 100)
        mm = poly_terms(lo, np.full(100, la), 1) @ beta
        b.plot(*project(mm[:, 1], mm[:, 0]), color="#8a8a8a", lw=0.25 if la % 5 else 0.6, zorder=2)
    pr = poly_terms(places.Ptolemy_Lon, places.Ptolemy_Lat, 1) @ beta
    px, py = project(pr[:, 1], pr[:, 0])
    tx, ty = project(places.Modern_Lon.to_numpy(), places.Modern_Lat.to_numpy())
    isf = places.City.isin(FAMOUS).to_numpy()
    for i in np.flatnonzero(isf):
        b.plot([px[i], tx[i]], [py[i], ty[i]], color="#222", lw=0.4, zorder=3)
    b.scatter(px[isf], py[isf], s=7, facecolors="white", edgecolors="#222", lw=0.4, zorder=4)
    for prov, col in PROV_COL.items():
        k = (places.province == prov).to_numpy()
        b.scatter(tx[k], ty[k], s=5, c=col, lw=0, zorder=5)
    for i in np.flatnonzero(isf):
        b.annotate(short_name(places.City.iloc[i]), (tx[i], ty[i]), xytext=(2, -5),
                   textcoords="offset points", fontsize=current().font_pt - 1.5,
                   path_effects=halo(), zorder=6)  # fmt: skip
    b.legend(handles=[
        Line2D([], [], color="#8a8a8a", lw=0.6, label="Ptolemy's graticule, order-1 map"),
        Line2D([], [], ls="", marker="o", ms=3, mfc="white", mec="#222",
               label="Ptolemy's position, corrected"),
        Line2D([], [], ls="", marker="o", ms=2.5, mfc="#222", mec="none", label="modern site"),
    ], loc="lower right", fontsize=current().font_pt - 1.5, framealpha=0.9)  # fmt: skip
    _label(b, "b")
    return _save(fig, out, "Figure_1_opening")


def fig_knowledge(bm, places, zones, cities, ktowns, out):
    """Fig. 4: what Ptolemy knew. (a) zone 1σ ellipses and 90 % regions, (b) leave-one-out
    residual vectors (corrected -> true position), (c) LOO error of coastal, inland and
    north-western towns."""
    fig = new_figure("Figure_4_knowledge")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.55], wspace=0.06)
    a, b, c = (fig.add_subplot(gs[i]) for i in range(3))
    zd, out_ = draw_zones(a, bm, places, zones, cities, 1)
    q = float(zd.q90.iloc[0])
    a.legend(
        handles=[
            Line2D([], [], color=C_1S_EDGE, lw=4, alpha=0.5, label="1σ ellipse (39.3 %)"),
            Line2D([], [], color=C_90_EDGE, lw=4, alpha=0.3, label=f"90 % region ({q:.2f}σ)"),
            Line2D([], [], ls="", marker="o", ms=3, mfc=C_OUT, mec="k",
                   label=f"outside 90 % ({int(out_.sum())})"),
        ],
        loc="lower right", fontsize=current().font_pt - 1.5, framealpha=0.9,
    )  # fmt: skip
    _label(a, "a")
    draw_basemap(b, bm, rivers=False, graticule=False, labels=False, scalebar=False)
    cc = cities[cities.degree == 1].set_index("City").loc[places.City]
    tx, ty = project(places.Modern_Lon.to_numpy(), places.Modern_Lat.to_numpy())
    o = ~cc.inside_90.to_numpy()
    for msk, col in ((~o, "#222"), (o, C_OUT)):
        b.quiver(tx[msk] - cc.east_km.to_numpy()[msk], ty[msk] - cc.north_km.to_numpy()[msk],
                 cc.east_km.to_numpy()[msk], cc.north_km.to_numpy()[msk], angles="xy",
                 scale_units="xy", scale=1, width=0.003, headwidth=3.5, headlength=4,
                 color=col, zorder=4)  # fmt: skip
    b.scatter(tx, ty, s=2.5, c="#222", lw=0, zorder=5)
    b.text(0.02, 0.02, "arrow: corrected position → modern site\n(leave-one-out, true scale)",
           transform=b.transAxes, fontsize=current().font_pt - 1.5,
           bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.0})  # fmt: skip
    _label(b, "b")
    groups = (("coastal", ktowns.coastal & ~ktowns.northwest),
              ("inland", ~ktowns.coastal & ~ktowns.northwest),
              ("north-west", ktowns.northwest))  # fmt: skip
    rng = np.random.default_rng(0)
    for j, (_lab, msk) in enumerate(groups):
        e = ktowns.error_km[msk].to_numpy()
        c.scatter(j + rng.uniform(-0.18, 0.18, len(e)), e, s=4, c="#666", lw=0, alpha=0.8)
        c.plot([j - 0.3, j + 0.3], [np.median(e)] * 2, color=C_OUT, lw=1.2)
        c.text(j, -12, f"n={len(e)}", ha="center", va="top", fontsize=current().font_pt - 1.5)
    c.set_xticks(range(3), [g[0] for g in groups], rotation=30)
    c.set_ylabel("leave-one-out error (km)")
    c.set_ylim(-30, None)
    c.set_box_aspect(1.45)
    c.yaxis.set_label_position("right")
    c.yaxis.tick_right()
    c.spines[["top", "left"]].set_visible(False)
    _label(c, "c")
    return _save(fig, out, "Figure_4_knowledge")


def fig_spatial(places, vg, sp_metrics, lisa, cov, out):
    """Fig. 5: (a) semivariogram of the residual vectors, (b) kriging gain (at the true site, an
    oracle, and at the predicted position) against the distance to the nearest control town,
    (c) calibration curve of the 90 % construction (LOO, blocks)."""
    from src.paper.ellipses_cov import km_xy

    fig = new_figure("Figure_5_spatial")
    gs = fig.add_gridspec(1, 3, wspace=0.42)
    a, b, c = (fig.add_subplot(gs[i]) for i in range(3))
    a.scatter(vg.h_km, vg.gamma_km2 / 1000, s=np.clip(vg.pairs, 8, 60) / 3, c="#222", zorder=3)
    f = sp_metrics["variogram_fit"]
    h = np.linspace(0, vg.hi_km.max(), 200)
    g = f["nugget_km2"] + f["partial_sill_km2"] * (1 - np.exp(-h / f["range_km"]))
    a.plot(h, g / 1000, color=OI["sky"], lw=1.0, label=f"exponential, range {f['range_km']:.0f} km")
    a.set_xlabel("distance between towns (km)")
    a.set_ylabel("semivariance (10³ km²)")
    a.set_ylim(0, None)
    a.legend(frameon=False, loc="lower right", fontsize=current().font_pt - 1.5)
    _label(a, "a")
    xy = km_xy(places.Modern_Lat, places.Modern_Lon)
    dd = np.hypot(*(xy[:, None, :] - xy[None, :, :]).transpose(2, 0, 1))
    np.fill_diagonal(dd, np.inf)
    nn = dd.min(1)
    li = lisa.set_index("City").loc[places.City]
    gain = (li.ols_error_km - li.gls_error_km).to_numpy()
    gain_p = (li.ols_error_km - li.gls_pred_error_km).to_numpy()
    b.axhline(0, color="#999", lw=0.5)
    b.scatter(nn, gain, s=6, c="#0072B2", lw=0, label="at the true site (oracle)")
    b.scatter(nn, gain_p, s=6, facecolors="none", edgecolors=OI["orange"], lw=0.5,
              label="at the predicted position")  # fmt: skip
    b.set_xlabel("distance to nearest control town (km)")
    b.set_ylabel("error reduction by kriging (km)")
    b.legend(frameon=False, loc="upper right", fontsize=current().font_pt - 1.5,
             handletextpad=0.2, borderaxespad=0.1)  # fmt: skip
    _label(b, "b")
    cv = cov[cov.degree == 1]
    for split, reg, col, ls, lab in (
        ("loo", "conformal_local", "#0072B2", "-", "conformal, LOO"),
        ("spatial", "conformal_local", "#0072B2", "--", "conformal, blocks"),
        ("loo", "gaussian", OI["orange"], "-", "Gaussian, LOO"),
    ):
        r = cv[(cv.split == split) & (cv.region == reg)].sort_values("level")
        c.plot(100 * r.level, 100 * r.observed, color=col, ls=ls, lw=0.9, label=lab)
    c.plot([10, 100], [10, 100], color="#666", lw=0.5, ls=":")
    c.set_xlabel("nominal coverage (%)")
    c.set_ylabel("observed coverage (%)")
    c.set_aspect("equal")
    c.legend(frameon=False, loc="upper left", fontsize=current().font_pt - 1.5)
    _label(c, "c")
    return _save(fig, out, "Figure_5_spatial")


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
        "ktowns": pd.read_csv(r / "knowledge/towns.csv"),
    }


__all__ = ["SIZES", "plt"]
