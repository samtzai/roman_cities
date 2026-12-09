"""
Stage ``paper_identification``: the 1σ ellipse as geographic evidence for candidate sites.

Worked example of the paper (after Romera et al. 2025, Archaeometry 67(5):1373-1390, who use the
geographic fit to Ptolemy's coordinates as one of four criteria, with the compliance with Roman
itineraries, Roman urban remains and the agreement with landscape descriptions). For a Ptolemaic
place with competing proposals (``data/identification_candidates.csv``):

* the order-1 map of the 98 gives the predicted position;
* the zone-local Σ at that position (``paper_ellipse_maps``) gives the 1σ ellipse (c = 1) and the
  95 % conformal region (radius ``q95``);
* every candidate gets its Mahalanobis distance ``d``, ``P = exp(-d²/2)`` (the probability that a
  Gaussian error falls farther than the candidate, ``P_out`` of Romera et al.), and whether it is
  inside the 1σ ellipse and the 95 % region; the Gaussian 95 % ellipse (2.448σ) and the global Σ
  are reported for comparison.

The example of the paper is Titulcia (Ptolemy II.6.57; Müller 10°20' E, 41°20' N; not among the
98), with the candidates discussed by Romera et al. (2025): Titulcia, Móstoles, Carranque and
Aranjuez. Candidate coordinates and their sources are in the CSV (Pleiades or Wikidata town
centres). ``--alt-reading`` scores the same candidates for another reading of the entry (the
13°0' E of the Xi and Omega recensions) as a sensitivity check.

    python3 -m src.paper.identification --data outputs/paper/data/places98.csv \\
        --candidates data/identification_candidates.csv --geodata data/geodata \\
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


def score(df: pd.DataFrame, cands: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    zm = zone_model(df, 1, cfg)
    rows, places = [], {}
    for city, g in cands.groupby("city", sort=False):
        p = poly_terms([g.ptol_lon.iloc[0]], [g.ptol_lat.iloc[0]], 1) @ zm["beta"]
        plat, plon = float(p[0, 0]), float(p[0, 1])
        s_loc = zm["sigma_at"](km_xy([plat], [plon])[0])
        s_glob = zm["sigma_global"]
        q95 = float(zm["qs"][0.95])
        a, b, az = ellipse_axes(s_loc)
        places[city] = {"ptol_lon": float(g.ptol_lon.iloc[0]),
                        "ptol_lat": float(g.ptol_lat.iloc[0]),
                        "pred_lat": plat, "pred_lon": plon, "sigma_local": s_loc.tolist(),
                        "sigma_global": np.asarray(s_glob).tolist(), "a_km": a, "b_km": b,
                        "azimuth_deg": az, "q95": q95, "gauss95": GAUSS95}  # fmt: skip
        r = east_north_km(g.lat - plat, g.lon - plon, g.lat)
        d = mahalanobis(r, s_loc)
        dg = mahalanobis(r, s_glob)
        for j, c in enumerate(g.itertuples()):
            rows.append({"city": city, "candidate": c.candidate, "lat": c.lat, "lon": c.lon,
                         "distance_km": float(np.hypot(*r[j])), "d_sigma": float(d[j]),
                         "P": float(np.exp(-0.5 * d[j] ** 2)), "in_1sigma": bool(d[j] <= 1),
                         "in_95": bool(d[j] <= q95), "in_gauss95": bool(d[j] <= GAUSS95),
                         "d_sigma_global": float(dg[j]),
                         "P_global": float(np.exp(-0.5 * dg[j] ** 2)),
                         "coord_source": getattr(c, "coord_source", ""),
                         "status": c.status})  # fmt: skip
    out = pd.DataFrame(rows).sort_values(["city", "d_sigma"]).reset_index(drop=True)
    return out, places


def alt_reading(df: pd.DataFrame, cands: pd.DataFrame, cfg: dict, lon: float, lat: float) -> dict:
    """Prediction and candidate d for another reading of the same entry (sensitivity check)."""
    alt = cands.copy()
    alt["ptol_lon"], alt["ptol_lat"] = lon, lat
    t, places = score(df, alt, cfg)
    p = next(iter(places.values()))
    cols = ["candidate", "distance_km", "d_sigma", "P", "in_1sigma", "in_95"]
    return {"ptol_lon": lon, "ptol_lat": lat, "pred_lat": p["pred_lat"],
            "pred_lon": p["pred_lon"], "q95": p["q95"],
            "candidates": t[cols].to_dict("records")}  # fmt: skip


def dms(v: float) -> str:
    """Degrees and minutes in LaTeX (13$^\\circ$0$'$)."""
    deg = int(np.floor(v + 1e-9))
    return f"{deg}$^\\circ${round((v - deg) * 60):d}$'$"


def macro_word(name: str) -> str:
    """ASCII letters of a name for a LaTeX macro (Móstoles -> Mostoles)."""
    a = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "".join(ch for ch in a.title() if ch.isalpha())


def table(t: pd.DataFrame, places: dict) -> str:
    rows = []
    for c in t.itertuples():
        yn = lambda v: "yes" if v else "no"  # noqa: E731
        rows.append(f"{c.candidate} & {c.distance_km:.0f} & {c.d_sigma:.2f} & {c.P:.2f} & "
                    f"{yn(c.in_1sigma)} & {yn(c.in_95)} & {c.d_sigma_global:.2f} \\\\")  # fmt: skip
    best = t.iloc[0]
    rat = [f"{best.P / r.P:.1f}" for r in t.iloc[1:].itertuples()]
    city = t.city.iloc[0]
    p = places[city]
    ratios = ", ".join(rat[:-1]) + " and " + rat[-1] if len(rat) > 1 else rat[0]
    cap = (
        f"Geographic fit of the candidate sites of {city} (Ptolemy {dms(p['ptol_lon'])}, "
        f"{dms(p['ptol_lat'])}) to the order-1 prediction of the 98 cities. Distance: km to the "
        "predicted position; $d$: Mahalanobis distance under the zone ellipse; "
        "$P=\\exp(-d^2/2)$: probability that a Gaussian error falls farther than the candidate. "
        "1$\\sigma$: inside the standard ellipse; 95\\,\\%: inside the conformal region "
        f"({p['q95']:.2f}$\\sigma$); "
        "$d_{\\mathrm{global}}$: $d$ under the global $\\Sigma$ of the 98, for comparison. "
        f"The $P$ of {best.candidate} is {ratios} "
        "times that of the other candidates, in the order of the table. "
        "Coordinates: Pleiades \\cite{Pleiades2016} for the Roman sites, Wikidata town "
        "centres otherwise (supplementary material). This is one of the four criteria of "
        "Romera et al.\\ \\cite{Romera2025}; the others (itineraries, Roman urban remains, "
        "landscape descriptions) are discussed in the text."
    )
    return (
        "% Generated by src/paper/identification.py from data/identification_candidates.csv.\n"
        "\\begin{table}[!tbp]\n\\centering\n"
        f"\\caption{{{cap}}}\n\\label{{tab:identification}}\n\\small\n"
        "\\begin{adjustbox}{max width=\\linewidth}\n"
        "\\begin{tabular}{lrrrccr}\n\\toprule\n"
        "Candidate & Distance (km) & $d$ ($\\sigma$) & $P$ & 1$\\sigma$ & 95\\,\\% & "
        "$d_{\\mathrm{global}}$ \\\\\n"
        "\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n"
    )


def table_sources(t: pd.DataFrame, places: dict, alt: dict | None) -> str:
    """Supplementary table: candidate coordinates, their source and the other reading."""
    city = t.city.iloc[0]
    p = places[city]
    esc = lambda v: str(v).replace("&", "\\&").replace("_", "\\_")  # noqa: E731
    yn = lambda v: "yes" if v else "no"  # noqa: E731
    by = {c["candidate"]: c for c in (alt or {}).get("candidates", [])}
    rows = []
    for c in t.itertuples():
        a = by.get(c.candidate)
        tail = f" & {a['d_sigma']:.2f} & {yn(a['in_1sigma'])} & {yn(a['in_95'])}" if a else ""
        rows.append(f"{c.candidate} & {c.lat:.4f} & {c.lon:.4f} & {esc(c.coord_source)}{tail} \\\\")
    alt_txt = ""
    if alt:
        alt_txt = (
            f" Last three columns: the same candidates for the reading {dms(alt['ptol_lon'])} E, "
            f"{dms(alt['ptol_lat'])} N of the $\\Xi$ and $\\Omega$ recensions "
            "\\cite{Grasshoff2019}, predicted at "
            f"{alt['pred_lat']:.2f}\\textdegree{{}} N, "
            f"{abs(alt['pred_lon']):.2f}\\textdegree{{}} W."
        )
    cap = (
        f"Candidate sites of {city} (Table~3 of the main text): WGS84 coordinates and their "
        "source. "
        f"Müller's reading {dms(p['ptol_lon'])} E, {dms(p['ptol_lat'])} N is predicted at "
        f"{p['pred_lat']:.2f}\\textdegree{{}} N, {abs(p['pred_lon']):.2f}\\textdegree{{}} W."
        + alt_txt
    )
    head = "Candidate & Lat (\\textdegree) & Lon (\\textdegree) & Source"
    spec = "lrrl"
    if alt:
        head += " & $d'$ ($\\sigma$) & 1$\\sigma$ & 95\\,\\%"
        spec += "rcc"
    return (
        "% Generated by src/paper/identification.py from data/identification_candidates.csv.\n"
        "\\begin{table}[!htbp]\n\\centering\n"
        f"\\caption{{{cap}}}\n\\label{{tab:s-identification}}\n\\small\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head} \\\\\n\\midrule\n"
        + "\n".join(rows)
        + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n"
    )


def numbers(t: pd.DataFrame, places: dict, alt: dict | None = None) -> str:
    """Macros \\numIdent... of the worked example (place-independent names)."""
    n = {}
    city = t.city.iloc[0]
    p = places[city]
    n["IdentPredLat"], n["IdentPredLon"] = f"{p['pred_lat']:.2f}", f"{p['pred_lon']:.2f}"
    n["IdentPredLonAbs"] = f"{abs(p['pred_lon']):.2f}"
    n["IdentAxisA"], n["IdentAxisB"] = f"{p['a_km']:.0f}", f"{p['b_km']:.0f}"
    n["IdentAzimuth"] = f"{p['azimuth_deg']:.0f}"
    n["IdentQnf"] = f"{p['q95']:.2f}"
    s = t[t.city == city].reset_index(drop=True)
    for c in s.itertuples():
        w = macro_word(c.candidate)
        n[f"Ident{w}D"] = f"{c.d_sigma:.2f}"
        n[f"Ident{w}P"] = f"{c.P:.2f}"
        n[f"Ident{w}Km"] = f"{c.distance_km:.0f}"
    words = ["Second", "Third", "Fourth", "Fifth"]
    for k in range(1, min(len(s), 5)):
        n[f"IdentBestOver{words[k - 1]}"] = f"{s.P.iloc[0] / s.P.iloc[k]:.1f}"
    n["IdentNInOne"] = str(int(s.in_1sigma.sum()))
    n["IdentNInNinetyFive"] = str(int(s.in_95.sum()))
    if alt:
        n["IdentAltPredLat"] = f"{alt['pred_lat']:.2f}"
        n["IdentAltPredLonAbs"] = f"{abs(alt['pred_lon']):.2f}"
        ds = [c["d_sigma"] for c in alt["candidates"]]
        km = [c["distance_km"] for c in alt["candidates"]]
        n["IdentAltMinD"], n["IdentAltMaxD"] = f"{min(ds):.1f}", f"{max(ds):.1f}"
        n["IdentAltMinKm"], n["IdentAltMaxKm"] = f"{min(km):.0f}", f"{max(km):.0f}"
        n["IdentAltNInNinetyFive"] = str(sum(bool(c["in_95"]) for c in alt["candidates"]))
    n["GaussNinetyFiveK"] = f"{GAUSS95:.3f}"
    return "\n".join(f"\\newcommand{{\\num{k}}}{{{v}}}" for k, v in n.items()) + "\n"


def figure(t: pd.DataFrame, places: dict, geodata: str, out: Path, params: dict) -> list[str]:
    from matplotlib.lines import Line2D

    from src.figures.basemap import Basemap, _save, draw_basemap, new_figure, project
    from src.figures.paper_hispania.figs import C_1S, C_1S_EDGE, C_90, C_90_EDGE, ellipse_ring
    from src.figures.style import current, make_style, use_style

    style = make_style("paper", params["figures"]["paper"])
    mm = 1 / 25.4
    style.sizes.update({"Figure_5_identification": (88 * mm, 88 * mm * 0.92)})
    bm = Basemap.from_cache(geodata)
    with use_style(style):
        fig = new_figure("Figure_5_identification")
        ax = fig.add_subplot()
        draw_basemap(ax, bm, rivers=False, graticule=False, scalebar=False, labels=False)
        city = t.city.iloc[0]
        p = places[city]
        s = np.asarray(p["sigma_local"])
        ax.fill(*ellipse_ring(p["pred_lat"], p["pred_lon"], s, p["q95"]), fc=C_90, alpha=0.25,
                ec=C_90_EDGE, lw=0.7, zorder=3)  # fmt: skip
        ax.plot(*ellipse_ring(p["pred_lat"], p["pred_lon"], s, p["gauss95"]), color=C_90_EDGE,
                lw=0.6, ls="--", zorder=3.2)  # fmt: skip
        ax.fill(*ellipse_ring(p["pred_lat"], p["pred_lon"], s, 1.0), fc=C_1S, alpha=0.45,
                ec=C_1S_EDGE, lw=0.7, zorder=3.5)  # fmt: skip
        px, py = project([p["pred_lon"]], [p["pred_lat"]])
        ax.scatter(px, py, marker="+", s=40, c="k", lw=0.8, zorder=6)
        c = t[t.city == city]
        cx, cy = project(c.lon.to_numpy(), c.lat.to_numpy())
        ax.scatter(cx, cy, s=14, c="#222", ec="white", lw=0.4, zorder=7)
        half = 3.4 * p["a_km"]
        # labels in two stacked columns (west / east of the candidates) with leader lines
        xm = float(np.median(cx))
        gap = 0.17 * half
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
            for i, y_ in zip(idx, ly, strict=True):
                r = c.iloc[i]
                ax.annotate(f"{r.candidate}\nd = {r.d_sigma:.2f}σ, P = {r.P:.2f}", (cx[i], cy[i]),
                            xytext=(cx[i] + side * 0.30 * half, y_), textcoords="data",
                            ha="left" if side > 0 else "right", va="center",
                            fontsize=current().font_pt - 1, zorder=8,
                            arrowprops={"arrowstyle": "-", "lw": 0.4,
                                        "color": "#444", "shrinkA": 0, "shrinkB": 2},
                            bbox={"fc": "white", "ec": "none", "alpha": 0.75,
                                  "pad": 0.5})  # fmt: skip
        x0, x1, y0, y1 = px[0] - half, px[0] + half, py[0] - half * 0.9, py[0] + half * 0.9
        fs = current().font_pt - 1.5
        for lo in np.arange(
            np.floor(p["pred_lon"]) - 4, np.ceil(p["pred_lon"]) + 4.5, 1.0
        ):  # own graticule (the basemap one labels Iberia)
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
                ax.text(x1, gy[k], f"{la:.1f}°N ", fontsize=fs, ha="right", va="bottom",
                        color="#555")  # fmt: skip
        sb = 50.0  # scale bar (km, equal-area map units)
        xs = [x1 - 0.08 * half - sb, x1 - 0.08 * half]
        ax.plot(xs, [y0 + 0.12 * half] * 2, color="k", lw=0.8)
        ax.text(x1 - 0.08 * half - sb / 2, y0 + 0.14 * half, "50 km", fontsize=fs, ha="center",
                va="bottom")  # fmt: skip
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.legend(handles=[
            Line2D([], [], color=C_1S_EDGE, lw=4, alpha=0.5, label="1σ ellipse"),
            Line2D([], [], color=C_90_EDGE, lw=4, alpha=0.3,
                   label=f"95 % conformal region ({p['q95']:.2f}σ)"),
            Line2D([], [], color=C_90_EDGE, lw=0.6, ls="--",
                   label=f"Gaussian 95 % ellipse ({p['gauss95']:.2f}σ)"),
            Line2D([], [], ls="", marker="+", mec="k", ms=5, label="predicted position"),
            Line2D([], [], ls="", marker="o", mfc="#222", mec="w", ms=3.5, label="candidate site"),
        ], loc="upper left", fontsize=current().font_pt - 1.5, framealpha=0.9)  # fmt: skip
        return _save(fig, out, "Figure_5_identification")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", default="outputs/paper/data/places98.csv")
    ap.add_argument("--candidates", default="data/identification_candidates.csv")
    ap.add_argument("--geodata", default="data/geodata")
    ap.add_argument("--output-dir", default="outputs/paper/identification")
    ap.add_argument(
        "--alt-reading",
        default=None,
        help="LON,LAT of another reading of the entry, reported as a sensitivity check",
    )
    args = ap.parse_args(argv)
    params = load_params()
    cfg = params["paper"]["ellipse_maps"]
    df = pd.read_csv(args.data)
    cands = pd.read_csv(args.candidates, comment="#")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t, places = score(df, cands, cfg)
    alt = None
    if args.alt_reading:
        lon, lat = (float(v) for v in args.alt_reading.split(","))
        alt = alt_reading(df, cands, cfg, lon, lat)
    t.to_csv(out / "candidates.csv", index=False)
    write_json({"places": places, "candidates": t.to_dict("records"), "alt_reading": alt},
               out / "metrics.json")  # fmt: skip
    (out / "Table_3_identification.tex").write_text(table(t, places), encoding="utf-8")
    (out / "Table_S11_identification_sources.tex").write_text(
        table_sources(t, places, alt), encoding="utf-8"
    )
    (out / "numbers_ident.tex").write_text(numbers(t, places, alt), encoding="utf-8")
    made = figure(t, places, args.geodata, out, params)
    print(t.round(3).to_string(index=False))
    print("\n".join(made))


if __name__ == "__main__":
    main()
