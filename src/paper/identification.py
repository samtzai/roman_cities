"""
Stage ``paper_identification``: the conformal regions as geographic evidence for candidate sites.

Worked examples of the paper (after Romera et al. 2025, Archaeometry 67(5):1373-1390, who use the
geographic fit to Ptolemy's coordinates as one of four criteria, with the compliance with Roman
itineraries, Roman urban remains and the agreement with landscape descriptions). For every
Ptolemaic place with competing proposals (``data/identification_candidates.csv``):

* the order-1 map of the 98 gives the predicted position;
* the zone-local Σ at that position (``paper_ellipse_maps``) gives the inner 68 % conformal region
  (the zone's 1σ ellipse scaled by ``q68``) and the 95 % conformal region (scaled by ``q95``);
* every candidate gets its Mahalanobis distance ``d``, ``P = exp(-d²/2)`` (the probability that a
  Gaussian error falls farther than the candidate, ``P_out`` of Romera et al.), and whether it is
  inside the 68 % and the 95 % regions (the 1σ flag is kept in the CSV as a diagnostic).

The examples of the paper are Laminium (Ptolemy II.6.57, catalogue 2.06.57.21; Müller = Xi
10°50' E, 39°55' N), the main one, and Intercatia of the Vaccaei (II.6.50, 2.06.50.03; 10°15' E,
43°25' N in Müller, Xi and Omega), the contrast; neither is among the 98. ``--readings``
(``data/identification_readings.csv``) scores the same candidates for the other readings of each
entry (Omega 10°20' E, 39°45' N for Laminium) as a sensitivity check.

    python3 -m src.paper.identification --data outputs/paper/data/places98.csv \\
        --candidates data/identification_candidates.csv \\
        --readings data/identification_readings.csv --geodata data/geodata \\
        --output-dir outputs/paper/identification
"""

from __future__ import annotations

import argparse
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.paper.core import east_north_km, ellipse_axes, mahalanobis, poly_terms
from src.paper.ellipses_cov import km_xy
from src.paper.zones import zone_model
from src.utils.io import write_json
from src.utils.params import load_params

Y_COLS = ["Modern_Lat", "Modern_Lon"]
GAUSS95 = float(np.sqrt(stats.chi2.ppf(0.95, 2)))
GREEK = {"Xi": "$\\Xi$", "Omega": "$\\Omega$", "Müller": 'M\\"uller'}


def _levels(cfg: dict) -> tuple[float, float]:
    return float(cfg.get("inner_level", 0.68)), float(cfg["conformal_level"])


def _score_city(zm: dict, g: pd.DataFrame, lon: float, lat: float, cfg: dict) -> tuple[dict, list]:
    lo_in, lo_out = _levels(cfg)
    q68, q95 = float(zm["qs"][lo_in]), float(zm["qs"][lo_out])
    p = poly_terms([lon], [lat], 1) @ zm["beta"]
    plat, plon = float(p[0, 0]), float(p[0, 1])
    s_loc = zm["sigma_at"](km_xy([plat], [plon])[0])
    s_glob = zm["sigma_global"]
    a, b, az = ellipse_axes(s_loc)
    place = {"ptol_lon": float(lon), "ptol_lat": float(lat), "pred_lat": plat, "pred_lon": plon,
             "sigma_local": s_loc.tolist(), "sigma_global": np.asarray(s_glob).tolist(),
             "a_km": a, "b_km": b, "azimuth_deg": az, "q68": q68, "q95": q95,
             "gauss95": GAUSS95}  # fmt: skip
    r = east_north_km(g.lat.to_numpy() - plat, g.lon.to_numpy() - plon, g.lat.to_numpy())
    d = mahalanobis(r, s_loc)
    dg = mahalanobis(r, s_glob)
    rows = []
    for j, c in enumerate(g.itertuples()):
        rows.append({"city": c.city, "candidate": c.candidate, "lat": c.lat, "lon": c.lon,
                     "distance_km": float(np.hypot(*r[j])), "d_sigma": float(d[j]),
                     "P": float(np.exp(-0.5 * d[j] ** 2)), "in_68": bool(d[j] <= q68),
                     "in_95": bool(d[j] <= q95), "in_1sigma": bool(d[j] <= 1),
                     "in_gauss95": bool(d[j] <= GAUSS95), "d_sigma_global": float(dg[j]),
                     "P_global": float(np.exp(-0.5 * dg[j] ** 2)),
                     "catalogue_id": getattr(c, "catalogue_id", ""),
                     "coord_source": getattr(c, "coord_source", ""), "url": getattr(c, "url", ""),
                     "proposed_by": getattr(c, "proposed_by", ""),
                     "status": c.status})  # fmt: skip
    return place, rows


def score(df: pd.DataFrame, cands: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Candidates of every place under the reading of the CSV (Müller's), in CSV order of places."""
    zm = zone_model(df, 1, cfg)
    rows, places = [], {}
    for city, g in cands.groupby("city", sort=False):
        places[city], r = _score_city(zm, g, g.ptol_lon.iloc[0], g.ptol_lat.iloc[0], cfg)
        rows += r
    order = {c: i for i, c in enumerate(places)}
    out = pd.DataFrame(rows)
    out = out.assign(_o=out.city.map(order)).sort_values(["_o", "d_sigma"]).drop(columns="_o")
    return out.reset_index(drop=True), places


def score_readings(df: pd.DataFrame, cands: pd.DataFrame, readings: pd.DataFrame,
                   cfg: dict) -> dict:  # fmt: skip
    """Every reading of every place: prediction, its shift from the main one and the candidates."""
    zm = zone_model(df, 1, cfg)
    out = {}
    for city, g in cands.groupby("city", sort=False):
        base, _ = _score_city(zm, g, g.ptol_lon.iloc[0], g.ptol_lat.iloc[0], cfg)
        rs = []
        for r in readings[readings.city == city].itertuples():
            p, rows = _score_city(zm, g, r.ptol_lon, r.ptol_lat, cfg)
            v = east_north_km(np.array([p["pred_lat"] - base["pred_lat"]]),
                              np.array([p["pred_lon"] - base["pred_lon"]]),
                              np.array([base["pred_lat"]]))[0]  # fmt: skip
            t = sorted(rows, key=lambda x: x["d_sigma"])
            keep = ["candidate", "distance_km", "d_sigma", "P", "in_68", "in_95", "in_1sigma"]
            rs.append({"reading": r.reading, "ptol_lon": float(r.ptol_lon),
                       "ptol_lat": float(r.ptol_lat), "pred_lat": p["pred_lat"],
                       "pred_lon": p["pred_lon"], "shift_km": float(np.hypot(*v)),
                       "dlon_arcmin": round(60 * (r.ptol_lon - base["ptol_lon"])),
                       "dlat_arcmin": round(60 * (r.ptol_lat - base["ptol_lat"])),
                       "source": r.source,
                       "candidates": [{k: x[k] for k in keep} for x in t]})  # fmt: skip
        out[city] = rs
    return out


def dms(v: float) -> str:
    """Degrees and minutes in LaTeX (13$^\\circ$0$'$)."""
    deg = int(np.floor(v + 1e-9))
    return f"{deg}$^\\circ${round((v - deg) * 60):d}$'$"


def macro_word(name: str) -> str:
    """ASCII letters of a name for a LaTeX macro (Villanueva de los Infantes ->
    VillanuevaDeLosInfantes)."""
    a = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "".join(ch for ch in a.title() if ch.isalpha())


def _differs(rs: list[dict]) -> list[dict]:
    """Readings whose coordinates differ from Müller's."""
    return [r for r in rs if r["reading"] != "Müller" and (r["dlon_arcmin"] or r["dlat_arcmin"])]


def _readings_text(city: str, rs: list[dict] | None) -> str:
    if not rs:
        return ""
    m = next(r for r in rs if r["reading"] == "Müller")
    same = [GREEK[r["reading"]] for r in rs if r["reading"] != "Müller" and r not in _differs(rs)]
    eq = "" if not same else " = " + " = ".join(same)
    txt = f'M\\"uller{eq} {dms(m["ptol_lon"])} E, {dms(m["ptol_lat"])} N'
    for r in _differs(rs):
        b = r["candidates"][0]
        txt += (
            f"; {GREEK[r['reading']]} {dms(r['ptol_lon'])} E, {dms(r['ptol_lat'])} N, which moves "
            f"the prediction {r['shift_km']:.0f} km "
            f"({b['candidate']} first, $d={b['d_sigma']:.2f}$)"
        )
    return txt


def table(t: pd.DataFrame, places: dict) -> str:
    yn = lambda v: "yes" if v else "no"  # noqa: E731
    rows = []
    q68 = q95 = None
    for city, s in t.groupby("city", sort=False):
        p = places[city]
        q68, q95 = p["q68"], p["q95"]
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{city}}} ({dms(p['ptol_lon'])} E, "
                    f"{dms(p['ptol_lat'])} N; predicted {p['pred_lat']:.2f}\\textdegree{{}} N, "
                    f"{abs(p['pred_lon']):.2f}\\textdegree{{}} W)}} \\\\")  # fmt: skip
        for c in s.itertuples():
            rows.append(f"\\quad {c.candidate} & {c.distance_km:.0f} & {c.d_sigma:.2f} & "
                        f"{c.P:.2f} & {yn(c.in_68)} & {yn(c.in_95)} \\\\")  # fmt: skip
    cap = (
        "Geographic fit of the candidate sites of Laminium and Intercatia (M\\\"uller's readings) "
        "to the order-1 prediction of the 98 towns. Distance: km to the predicted position; $d$: "
        "Mahalanobis distance under the zone $\\Sigma$; $P=\\exp(-d^2/2)$: probability that a "
        "Gaussian error falls farther than the candidate. 68\\,\\% and 95\\,\\%: inside the "
        f"conformal regions ({q68:.2f}$\\sigma$ and {q95:.2f}$\\sigma$). Coordinates and sources "
        "of the candidates, and the other readings of the entries, in Table~S11."
    )
    return (
        "% Generated by src/paper/identification.py from data/identification_candidates.csv.\n"
        "\\begin{table}[!tbp]\n\\centering\n"
        f"\\caption{{{cap}}}\n\\label{{tab:identification}}\n\\small\n"
        "\\begin{adjustbox}{max width=\\linewidth}\n"
        "\\begin{tabular}{lrrrcc}\n\\toprule\n"
        "Candidate & Distance (km) & $d$ ($\\sigma$) & $P$ & 68\\,\\% & 95\\,\\% \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n"
    )


def table_sources(t: pd.DataFrame, places: dict, reads: dict | None) -> str:
    """Supplementary table: candidate coordinates, their source and the readings of the entries."""
    esc = lambda v: str(v).replace("&", "\\&").replace("_", "\\_").replace("%", "\\%")  # noqa: E731
    rows = []
    for city, s in t.groupby("city", sort=False):
        rs = (reads or {}).get(city)
        alt = {
            r["reading"]: {c["candidate"]: c for c in r["candidates"]} for r in _differs(rs or [])
        }
        p = places[city]
        read = _readings_text(city, rs) or f"{dms(p['ptol_lon'])} E, {dms(p['ptol_lat'])} N"
        rows.append(f"\\multicolumn{{6}}{{l}}{{\\textit{{{city}}}, "
                    f"entry {esc(s.catalogue_id.iloc[0])}: {read}}} \\\\")  # fmt: skip
        for c in s.itertuples():
            a = [f"{v[c.candidate]['d_sigma']:.2f}" for v in alt.values()]
            rows.append(f"\\quad {c.candidate} & {c.lat:.4f} & {c.lon:.4f} & "
                        f"{esc(c.coord_source)} & \\url{{{c.url}}} & "
                        f"{a[0] if a else '--'} \\\\")  # fmt: skip
    cap = (
        "Candidate sites of the worked examples (Table~3 of the main text): WGS84 coordinates, "
        "their source (Pleiades representative point for the Roman sites, Wikidata coordinates of "
        "the town otherwise; accessed December 2026) and the readings of each entry in "
        "M\\\"uller's edition and in the $\\Xi$ and $\\Omega$ recensions \\cite{Grasshoff2019}. "
        "$d'$: Mahalanobis distance under the reading that differs from M\\\"uller's "
        "($\\Omega$ for Laminium; the three readings of Intercatia coincide)."
    )
    return (
        "% Generated by src/paper/identification.py from data/identification_candidates.csv.\n"
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{{cap}}}\n\\label{{tab:s-identification}}\n\\small\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{lrrllr}\n\\toprule\n"
        "Candidate & Lat (\\textdegree) & Lon (\\textdegree) & Source & URL & "
        "$d'$ ($\\sigma$) \\\\\n"
        "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


def numbers(t: pd.DataFrame, places: dict, reads: dict | None = None) -> str:
    """Macros \\numIdent... of the worked examples (\\numIdent<Place><Candidate>D, ...)."""
    n = {}
    first = next(iter(places.values()))
    n["IdentQSixtyEight"] = f"{first['q68']:.2f}"
    n["IdentQnf"] = f"{first['q95']:.2f}"
    n["IdentPSixtyEight"] = f"{np.exp(-0.5 * first['q68'] ** 2):.2f}"
    n["IdentPNinetyFive"] = f"{np.exp(-0.5 * first['q95'] ** 2):.3f}"
    for city, s in t.groupby("city", sort=False):
        w0 = "Ident" + macro_word(city)
        p = places[city]
        s = s.reset_index(drop=True)
        n[f"{w0}PredLat"], n[f"{w0}PredLonAbs"] = (
            f"{p['pred_lat']:.2f}",
            f"{abs(p['pred_lon']):.2f}",
        )
        n[f"{w0}AxisA"], n[f"{w0}AxisB"] = f"{p['a_km']:.0f}", f"{p['b_km']:.0f}"
        n[f"{w0}AxisASixtyEight"] = f"{p['q68'] * p['a_km']:.0f}"
        n[f"{w0}AxisBSixtyEight"] = f"{p['q68'] * p['b_km']:.0f}"
        n[f"{w0}AxisANf"] = f"{p['q95'] * p['a_km']:.0f}"
        n[f"{w0}AxisBNf"] = f"{p['q95'] * p['b_km']:.0f}"
        for c in s.itertuples():
            w = w0 + macro_word(c.candidate)
            n[f"{w}D"], n[f"{w}P"], n[f"{w}Km"] = (
                f"{c.d_sigma:.2f}",
                f"{c.P:.2f}",
                f"{c.distance_km:.0f}",
            )
        n[f"{w0}NCand"] = str(len(s))
        n[f"{w0}NInSixtyEight"] = str(int(s.in_68.sum()))
        n[f"{w0}NInNinetyFive"] = str(int(s.in_95.sum()))
        n[f"{w0}NInOne"] = str(int(s.in_1sigma.sum()))
        n[f"{w0}MinP"], n[f"{w0}MaxP"] = f"{s.P.min():.2f}", f"{s.P.max():.2f}"
        n[f"{w0}MinKm"], n[f"{w0}MaxKm"] = (
            f"{s.distance_km.min():.0f}",
            f"{s.distance_km.max():.0f}",
        )
        n[f"{w0}BestOverSecond"] = f"{s.P.iloc[0] / s.P.iloc[1]:.1f}"
        n[f"{w0}BestOverLast"] = f"{s.P.iloc[0] / s.P.iloc[-1]:.1f}"
        for r in _differs((reads or {}).get(city, [])):
            wr = w0 + macro_word(r["reading"])
            n[f"{wr}ShiftKm"] = f"{r['shift_km']:.0f}"
            n[f"{wr}PredLat"], n[f"{wr}PredLonAbs"] = (
                f"{r['pred_lat']:.2f}",
                f"{abs(r['pred_lon']):.2f}",
            )
            n[f"{wr}DLonArcmin"], n[f"{wr}DLatArcmin"] = (
                str(abs(r["dlon_arcmin"])),
                str(abs(r["dlat_arcmin"])),
            )
            b = r["candidates"][0]
            n[f"{wr}Best"] = b["candidate"]
            n[f"{wr}BestD"], n[f"{wr}BestP"] = f"{b['d_sigma']:.2f}", f"{b['P']:.2f}"
            n[f"{wr}NInSixtyEight"] = str(sum(bool(c["in_68"]) for c in r["candidates"]))
            for c in r["candidates"]:
                n[f"{wr}{macro_word(c['candidate'])}D"] = f"{c['d_sigma']:.2f}"
    n["GaussNinetyFiveK"] = f"{GAUSS95:.3f}"
    return "\n".join(f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in n.items()) + "\n"


def _panel(ax, bm, t, p, city, letter, legend):
    from matplotlib.lines import Line2D

    from src.figures.basemap import draw_basemap, project
    from src.figures.paper_hispania.figs import C_1S, C_1S_EDGE, C_90, C_90_EDGE, ellipse_ring
    from src.figures.style import current

    draw_basemap(ax, bm, rivers=False, graticule=False, scalebar=False, labels=False)
    s = np.asarray(p["sigma_local"])
    ax.fill(*ellipse_ring(p["pred_lat"], p["pred_lon"], s, p["q95"]), fc=C_90, alpha=0.25,
            ec=C_90_EDGE, lw=0.7, zorder=3)  # fmt: skip
    ax.fill(*ellipse_ring(p["pred_lat"], p["pred_lon"], s, p["q68"]), fc=C_1S, alpha=0.40,
            ec=C_1S_EDGE, lw=0.7, zorder=3.5)  # fmt: skip
    px, py = project([p["pred_lon"]], [p["pred_lat"]])
    ax.scatter(px, py, marker="+", s=40, c="k", lw=0.8, zorder=6)
    c = t[t.city == city].reset_index(drop=True)
    cx, cy = project(c.lon.to_numpy(), c.lat.to_numpy())
    ax.scatter(cx, cy, s=12, c="#222", ec="white", lw=0.4, zorder=7)
    half = 3.0 * p["q68"] * p["a_km"] / 1.584 * 1.0
    fs = current().font_pt - 1.5
    # labels in two stacked columns (west / east of the candidates) with leader lines
    xm = float(np.median(cx))
    gap = 0.135 * half
    for side in (-1, 1):
        idx = [i for i in range(len(cx)) if (cx[i] < xm) == (side < 0)]
        if side > 0 and len(cx) % 2 == 1:
            idx = [i for i in range(len(cx)) if cx[i] >= xm]
        idx.sort(key=lambda i: -cy[i])
        ly = []
        for i in idx:
            y_ = cy[i] if not ly else min(cy[i], ly[-1] - gap)
            ly.append(y_)
        if ly:  # centre the stack on the points
            shift = float(np.mean([cy[i] for i in idx]) - np.mean(ly))
            ly = [v + shift for v in ly]
        lx = (
            (min(cx[i] for i in idx) - 0.22 * half)
            if side < 0
            else (max(cx[i] for i in idx) + 0.22 * half)
        )
        for i, y_ in zip(idx, ly, strict=True):
            r = c.iloc[i]
            ax.annotate(f"{r.candidate}\nd = {r.d_sigma:.2f}σ, P = {r.P:.2f}", (cx[i], cy[i]),
                        xytext=(lx, y_), textcoords="data",
                        ha="left" if side > 0 else "right", va="center", fontsize=fs + 0.5,
                        zorder=8, linespacing=0.95,
                        arrowprops={"arrowstyle": "-", "lw": 0.4, "color": "#444",
                                    "shrinkA": 0, "shrinkB": 2},
                        bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 0.4})  # fmt: skip
    x0, x1, y0, y1 = px[0] - half, px[0] + half, py[0] - half * 0.95, py[0] + half * 0.95
    for lo in np.arange(np.floor(p["pred_lon"]) - 4, np.ceil(p["pred_lon"]) + 4.5, 1.0):
        gx, gy = project(np.full(50, lo), np.linspace(p["pred_lat"] - 4, p["pred_lat"] + 4, 50))
        ax.plot(gx, gy, color="#d0d0d0", lw=0.3, zorder=1.5)
        k = np.argmin(np.abs(gy - y0))
        if x0 < gx[k] < x1:
            ax.text(gx[k], y0, f"{abs(lo):.0f}°W ", fontsize=fs, ha="center", va="bottom",
                    color="#555")  # fmt: skip
    for la in np.arange(np.floor(p["pred_lat"]) - 3, np.ceil(p["pred_lat"]) + 3.5, 0.5):
        gx, gy = project(np.linspace(p["pred_lon"] - 5, p["pred_lon"] + 5, 50), np.full(50, la))
        ax.plot(gx, gy, color="#d0d0d0", lw=0.3, zorder=1.5)
        k = np.argmin(np.abs(gx - x1))
        if y0 < gy[k] < y1:
            ax.text(x1, gy[k], f"{la:.1f}°N ", fontsize=fs, ha="right", va="bottom", color="#555")
    sb = 50.0  # scale bar (km, equal-area map units)
    xs = [x1 - 0.08 * half - sb, x1 - 0.08 * half]
    ax.plot(xs, [y0 + 0.12 * half] * 2, color="k", lw=0.8)
    ax.text(x1 - 0.08 * half - sb / 2, y0 + 0.14 * half, "50 km", fontsize=fs, ha="center",
            va="bottom")  # fmt: skip
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.text(0.02, 0.98, f"({letter}) {city}", transform=ax.transAxes, ha="left", va="top",
            fontsize=current().font_pt + 0.5, fontweight="bold",
            bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.0})  # fmt: skip
    if legend:
        ax.legend(handles=[
            Line2D([], [], color=C_1S_EDGE, lw=4, alpha=0.5,
                   label=f"68 % conformal region ({p['q68']:.2f}σ)"),
            Line2D([], [], color=C_90_EDGE, lw=4, alpha=0.3,
                   label=f"95 % conformal region ({p['q95']:.2f}σ)"),
            Line2D([], [], ls="", marker="+", mec="k", ms=5, label="predicted position"),
            Line2D([], [], ls="", marker="o", mfc="#222", mec="w", ms=3.5, label="candidate site"),
        ], loc="lower left", fontsize=fs, framealpha=0.9)  # fmt: skip


def figure(t: pd.DataFrame, places: dict, geodata: str, out: Path, params: dict) -> list[str]:
    from src.figures.basemap import Basemap, _save, new_figure
    from src.figures.style import make_style, use_style

    style = make_style("paper", params["figures"]["paper"])
    mm = 1 / 25.4
    style.sizes.update({"Figure_5_identification": (183 * mm, 183 * mm * 0.47)})
    bm = Basemap.from_cache(geodata)
    with use_style(style):
        fig = new_figure("Figure_5_identification")
        axs = fig.subplots(1, len(places))
        for k, (ax, city) in enumerate(zip(np.atleast_1d(axs), places, strict=True)):
            _panel(ax, bm, t, places[city], city, "ab"[k], legend=k == 0)
        return _save(fig, out, "Figure_5_identification")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--candidates", default="data/identification_candidates.csv")
    ap.add_argument("--readings", default="data/identification_readings.csv")
    ap.add_argument("--geodata", default="data/geodata")
    ap.add_argument("--output-dir", default="outputs/paper/identification")
    args = ap.parse_args(argv)
    params = load_params()
    cfg = params["paper"]["ellipse_maps"]
    df = pd.read_csv(args.data)
    cands = pd.read_csv(args.candidates, comment="#")
    reads = None
    if args.readings and Path(args.readings).exists():
        reads = score_readings(df, cands, pd.read_csv(args.readings, comment="#"), cfg)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t, places = score(df, cands, cfg)
    t.to_csv(out / "candidates.csv", index=False)
    write_json({"places": places, "candidates": t.to_dict("records"), "readings": reads},
               out / "metrics.json")  # fmt: skip
    (out / "Table_3_identification.tex").write_text(table(t, places), encoding="utf-8")
    (out / "Table_S11_identification_sources.tex").write_text(
        table_sources(t, places, reads), encoding="utf-8"
    )
    (out / "numbers_ident.tex").write_text(numbers(t, places, reads), encoding="utf-8")
    made = figure(t, places, args.geodata, out, params)
    cols = ["city", "candidate", "distance_km", "d_sigma", "P", "in_68", "in_95"]
    print(t[cols].round(3).to_string(index=False))
    print("\n".join(made))


if __name__ == "__main__":
    main()
