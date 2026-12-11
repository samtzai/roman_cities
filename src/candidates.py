"""
Candidate finder, literal inverse and "Ask an LLM" prompt of the calculator (runtime, no
pipeline dependencies; numpy and pandas only, so it ships in the wheel).

* **Candidate finder** (modern position -> Ptolemy entries). The forward map of a method (with
  its terrain prior) has been applied to every point entry of Ptolemy's catalogue for the area,
  identified or not, by the export stages (``candidates.json``: position and radius scale ``s`` of
  every entry). For a modern site the entries are ranked by the **normalised distance**
  ``d / s`` (km over the entry's conformal scale), which orders them exactly as the smallest
  conformal confidence level whose circle contains the site (read from ``cal_q``, the quantiles
  of the calibration scores at 1 %, ..., 99 %). An entry whose 80 % circle contains the site has
  level <= 80 %.
* **Literal inverse** (modern position -> where Ptolemy would have put it): the affine part of a
  method's map solved for Ptolemy's coordinates (the province / region map chosen by the
  majority of the 5 nearest known places in the **modern** frame). The terrain prior is not
  inverted: it is a many-to-one correction of the modern estimate, and Ptolemy's coordinates are
  not constrained by terrain. The 90 % radius at that point is carried back through the inverse
  linear map as an ellipse in degrees (an approximation: it treats the radius as isotropic).
* **Prompt** for a large language model: a self-contained text with the query, the results and
  instructions to rely only on the data and sources given (``build_prompt``). Nothing is sent
  anywhere; ``calculator/calc.js`` builds the very same text in the browser.

``calculator/calc.js`` mirrors every function of this module; ``tests/test_candidates.py`` runs
``node calculator/check_candidates.js`` and compares both.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

PLEIADES_URL = "https://pleiades.stoa.org/places/{}"
SITE_TYPES = ("city", "port")  # default search space: settlements and ports
KM_PER_DEG_LAT = math.pi / 180.0 * 6371.0088
# twelfths of a degree written as Ptolemy's sums of unit fractions (2/3 counts as one sign)
FRACTIONS_12 = ("", "1/12", "⅙", "¼", "⅓", "⅓ 1/12", "½", "½ 1/12", "⅔", "½ ¼", "½ ⅓", "⅔ ¼")
PROMPT_URL_MAX = 8000  # longest prefilled chatgpt.com / claude.ai link offered by the page


# ----------------------------------------------------------------------------- formatting
def ptolemy_text(x: float) -> str:
    """Degrees to 1/12 (5') in Ptolemy's style: ``7.75 -> '7½ ¼'``, ``40.4 -> '40⅓ 1/12'``"""
    sign = "-" if x < 0 else ""
    k = int(math.floor(abs(x) * 12 + 0.5 + 1e-9))
    deg, frac = divmod(k, 12)
    f = FRACTIONS_12[frac]
    if not f:
        return f"{sign}{deg}"
    return f"{sign}{deg} {f}" if f[0].isdigit() else f"{sign}{deg}{f}"


def fixed(x: float | None, d: int) -> str:
    """Same as JavaScript's ``toFixed`` for the values used here (``'-'`` for missing)."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    return f"{x:.{d}f}"


def pleiades_url(pid: str | int | None) -> str:
    return PLEIADES_URL.format(pid) if pid not in (None, "", -1) else ""


# ----------------------------------------------------------------------------- levels
def smallest_level(score: np.ndarray, cal_q: list[float]) -> np.ndarray:
    """
    Smallest conformal level (0.01 .. 0.99) whose circle contains a site at normalised distance
    ``score`` (``d / s``); NaN when even the 99 % circle does not.
    """
    q = np.asarray(cal_q, float)
    idx = np.searchsorted(q, np.asarray(score, float), side="left")
    return np.where(idx < len(q), (idx + 1) / 100.0, np.nan)


# ----------------------------------------------------------------------------- catalogue
class CandidateCatalogue:
    """``candidates.json`` of a bundle: every catalogue entry of the area and its predictions."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data
        e = data["entries"]
        ident = data["idents"]
        self.entries = pd.DataFrame(
            {
                "catalogue_id": e["id"],
                "name": e["name"],
                "ptol_lon": e["plon"],
                "ptol_lat": e["plat"],
                "recension": [data["recensions"][i] for i in e["rec"]],
                "province": [data["provinces"][i] for i in e["prov"]],
                "region": [data["regions"][i] if i >= 0 else None for i in e["reg"]],
                "feature_type": [data["types"][i] for i in e["type"]],
                "known": e["known"],
                "gap": e["gap"],
                "site": e["site"],
                "identified": [i >= 0 for i in e["ident"]],
                "identification": [ident[i][0] if i >= 0 else "" for i in e["ident"]],
                "ident_lat": [ident[i][1] if i >= 0 else np.nan for i in e["ident"]],
                "ident_lon": [ident[i][2] if i >= 0 else np.nan for i in e["ident"]],
                "pleiades": [ident[i][3] if i >= 0 else "" for i in e["ident"]],
                "ident_confidence": [ident[i][4] if i >= 0 else "" for i in e["ident"]],
            }
        )
        self.pred = {
            mid: {k: np.asarray(v[k], float) for k in ("lat", "lon", "s")}
            for mid, v in data["pred"].items()
        }

    def find(
        self,
        lat: float,
        lon: float,
        method: dict[str, Any],
        n: int = 10,
        types: str = "sites",
        override: dict[int, tuple[float, float]] | None = None,
        drop: set[int] | None = None,
    ) -> pd.DataFrame:
        """
        Top ``n`` entries for a modern site with ``method`` (a record of ``models.json``).
        ``types``: ``'sites'`` (settlements and ports) or ``'all'`` point features. ``override``
        replaces the predicted position of some entries (validation: their leave-one-out
        position) and ``drop`` removes entries.
        """
        from .calculator import haversine_km
        from .method_ellipse import ellipse_of
        from .method_ellipse import mahal as ellipse_mahal
        from .paper.core import east_north_km

        p = self.pred[method["id"]]
        plat, plon = p["lat"].copy(), p["lon"].copy()
        for i, (la, lo) in (override or {}).items():
            plat[i], plon[i] = la, lo
        keep = np.ones(len(plat), bool)
        if types == "sites":
            keep &= self.entries.feature_type.isin(SITE_TYPES).to_numpy()
        for i in drop or ():
            keep[i] = False
        idx = np.where(keep)[0]
        d = haversine_km(lat, lon, plat[idx], plon[idx])
        score = d / p["s"][idx]
        order = np.lexsort((idx, score))[:n]
        idx, d, score = idx[order], d[order], score[order]
        u = method["uncertainty"]
        q80, q90 = u["q"]["0.8"], u["q"]["0.9"]
        level = smallest_level(score, u["cal_q"])
        out = self.entries.iloc[idx].reset_index(drop=True)
        out.insert(0, "rank", np.arange(1, len(idx) + 1))
        out.insert(1, "index", idx)
        out["pred_lat"], out["pred_lon"] = plat[idx], plon[idx]
        out["distance_km"] = d
        out["radius_80"], out["radius_90"] = p["s"][idx] * q80, p["s"][idx] * q90
        out["d_over_r90"] = d / out.radius_90.to_numpy()
        out["level"] = level
        out["in80"] = ~np.isnan(level) & (level <= 0.80 + 1e-9)
        out["in90"] = ~np.isnan(level) & (level <= 0.90 + 1e-9)
        # the method's 68 % and 95 % conformal regions (global Σ; per region in the Empire)
        regs = out["region"].to_numpy() if "region" in out else [None] * len(out)
        d_s, in68, in95 = (
            np.full(len(out), np.nan),
            np.zeros(len(out), bool),
            np.zeros(len(out), bool),
        )
        for j, rg in enumerate(regs):
            e = ellipse_of(method, rg)
            if e is None:
                continue
            r = east_north_km(lat - plat[idx[j]], lon - plon[idx[j]], lat)
            d_s[j] = float(ellipse_mahal(r, e["sigma"])[0])
            in68[j] = d_s[j] <= e["q68"]
            in95[j] = d_s[j] <= e["q95"]
        out["d_sigma"] = d_s
        out["in68"] = in68
        out["in95"] = in95
        out["ptol_lon_text"] = [ptolemy_text(x) for x in out.ptol_lon]
        out["ptol_lat_text"] = [ptolemy_text(x) for x in out.ptol_lat]
        out["pleiades_url"] = [pleiades_url(x) for x in out.pleiades]
        return out


# ----------------------------------------------------------------------------- inverse
def ellipse(m_inv: np.ndarray, sx: float, sy: float) -> dict[str, float]:
    """
    Image of a circle (semi-axes ``sx``, ``sy`` in the two modern coordinates) through the
    2 x 2 inverse map ``m_inv``: half-widths in Ptolemy longitude / latitude, semi-axes and the
    angle of the major axis (degrees counter-clockwise from Ptolemy's east).
    ``m_inv`` maps (modern x, modern y) to (Ptolemy lon, Ptolemy lat).
    """
    m = m_inv @ np.diag([sx, sy])
    c = m @ m.T
    tr, det = c[0, 0] + c[1, 1], c[0, 0] * c[1, 1] - c[0, 1] ** 2
    disc = math.sqrt(max(tr * tr / 4 - det, 0.0))
    l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 0.0)
    angle = 0.5 * math.degrees(math.atan2(2 * c[0, 1], c[0, 0] - c[1, 1]))
    return {
        "pm_lon": math.sqrt(c[0, 0]),
        "pm_lat": math.sqrt(c[1, 1]),
        "semi_major": math.sqrt(l1),
        "semi_minor": math.sqrt(l2),
        "angle": angle,
    }


def solve2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a^-1 b`` for a 2 x 2 matrix written out (identical in calc.js)."""
    det = a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    return np.array(
        [(a[1, 1] * b[0] - a[0, 1] * b[1]) / det, (-a[1, 0] * b[0] + a[0, 0] * b[1]) / det]
    )


def inv2(a: np.ndarray) -> np.ndarray:
    det = a[0, 0] * a[1, 1] - a[0, 1] * a[1, 0]
    return np.array([[a[1, 1], -a[0, 1]], [-a[1, 0], a[0, 0]]]) / det


def modern_vote(
    lat: float, lon: float, ref_lat, ref_lon, labels: list, k: int, exclude: int = -1
) -> int:
    """Index (into the reference places) that carries the majority of the ``k`` nearest."""
    from .calculator import haversine_km

    d = haversine_km(lat, lon, np.asarray(ref_lat, float), np.asarray(ref_lon, float))
    if exclude >= 0:
        d[exclude] = np.inf
    idx = np.argsort(d, kind="stable")[:k]
    votes: dict[Any, int] = {}
    for j in idx:
        votes[labels[j]] = votes.get(labels[j], 0) + 1
    top = max(votes.values())
    return int(next(j for j in idx if votes[labels[j]] == top))


# ----------------------------------------------------------------------------- prompt
def _pct(x: float | None) -> str:
    return "-" if x is None else f"{100 * x:.1f} %"


def _site(s: dict[str, Any]) -> str:
    url = f" <{s['pleiades']}>" if s.get("pleiades") else ""
    return f"{s['name']} ({fixed(s['km'], 0)} km){url}"


def build_prompt(ctx: dict[str, Any]) -> str:
    """
    Self-contained prompt for a large language model from the context of a query (see
    ``Calculator.prompt_context``). Plain text; the same function exists in calc.js.
    """
    lines: list[str] = []
    add = lines.append
    add(
        "You are helping a researcher interpret the output of the Ptolemy calculator "
        "(roman_cities), a statistical correction of the coordinates in Claudius Ptolemy's "
        "Geography (2nd century AD) into modern latitude and longitude."
    )
    add("")
    add("## Rules for your answer")
    add("1. Rely ONLY on the data in this prompt and on the sources listed under Sources.")
    add(
        "2. Do not invent identifications, places, coordinates, excavations or bibliographic "
        "references. Do not cite any work that is not listed under Sources; if another source "
        "could help, say what to look for instead of citing it."
    )
    paper = ctx.get("paper")
    add(
        "3. Model positions are statistical estimates with the uncertainty given (the 68 % "
        "conformal region, which should contain about 68 % of real sites, and the 95 % "
        "conformal region, about 95 %). Say explicitly how uncertain each statement is."
    )
    add(
        "4. A candidate is a hypothesis, not an identification: being inside a region means "
        "'compatible with Ptolemy's coordinates', nothing more. Many unidentified entries can "
        "be compatible with the same site."
    )
    add(
        "5. End with a short list of what the researcher should verify (e.g. the Pleiades "
        "pages, the catalogue entry and both recensions, epigraphy, archaeology of the site)."
    )
    add("")
    add("## The model")
    if paper:
        add(
            f"Area: {ctx['area']}. Correction: the method of the paper, a polynomial map of "
            f"Ptolemy's coordinates fitted on {ctx['n_known']} places whose real site is known. "
            "The uncertainty is the covariance of the residuals of the "
            f"{paper['k_local']} known places whose predictions are nearest (shrunk towards the "
            "global covariance), scaled to a 68 % and a 95 % conformal region (radii in sigma "
            "units). Errors and coverage below are leave-one-out (each place left out of the fit)."
        )
        add(
            "Validation: this is the fit validated in the paper (98 curated cities of Hispania)."
            if paper["validated"]
            else "Validation: the paper validated the method only on the 98 curated cities of "
            "Hispania; on this area it is an extension, to be used as indicative."
        )
        if paper["kriging"]:
            add(
                "Kriging: the order-1 position is corrected with the residuals of nearby known "
                "places (GLS map plus simple kriging of its residuals)."
            )
        for m in ctx["methods"]:
            add(
                f"- {m['label']}: mean error {fixed(m['mae_km'], 1)} km (spatial blocks "
                f"{fixed(m['block_mae_km'], 1)} km); the 68 % region covers "
                f"{_pct(m['cov68'])}, the 95 % region {_pct(m['cov95'])}."
            )
    else:
        add(
            f"Area: {ctx['area']}. Correction: affine maps fitted on {ctx['n_known']} places "
            "whose real site is known; an optional terrain prior moves an estimate towards "
            "low, flat land. The uncertainty is the covariance ellipse of each method's "
            "leave-one-out errors (one per region in the Empire), scaled to a 68 % and a 95 % "
            "conformal region (radii in sigma units). Errors and coverage below are leave-one-out "
            "(each place left out of the fit)."
        )
        for m in ctx["methods"]:
            add(
                f"- {m['label']}: mean error {fixed(m['mae_km'], 1)} km; the 68 % region "
                f"covers {_pct(m['cov68'])}, the 95 % region {_pct(m['cov95'])}."
            )
        add(f"Terrain prior applied: {'yes' if ctx['prior_on'] else 'no'}.")
    add("")
    add("## Query")
    if ctx.get("name"):
        add(f"Place name given by the user: {ctx['name']}")
    fw, md = ctx.get("forward"), ctx.get("modern")
    if fw:
        where = (
            f"{fw['region_name']} / {fw['province']}" if fw.get("region_name") else fw["province"]
        )
        add(
            f"Ptolemy's coordinates: longitude {fixed(fw['ptol_lon'], 4)} "
            f"({ptolemy_text(fw['ptol_lon'])}), latitude {fixed(fw['ptol_lat'], 4)} "
            f"({ptolemy_text(fw['ptol_lat'])})."
        )
        add(f"Province used by the maps: {where} ({fw['how']}).")
    if md:
        add(f"Modern position: latitude {fixed(md['lat'], 4)}, longitude {fixed(md['lon'], 4)}.")
    if fw:
        add("")
        add("## Result 1: Ptolemy's coordinates -> modern position")
        if fw.get("not_modelled"):
            add(f"Not modelled: {fw['not_modelled']}.")
        for r in fw["results"]:
            if not _isnan_val(r.get("a_km")):
                add(
                    f"- {r['label']}: latitude {fixed(r['lat'], 4)}, longitude "
                    f"{fixed(r['lon'], 4)}; 68 % region {fixed(r['q68'], 2)} sigma "
                    f"({fixed(r['q68'] * r['a_km'], 0)} x {fixed(r['q68'] * r['b_km'], 0)} km, "
                    f"major axis {fixed(r['azimuth_deg'], 0)} degrees from north), 95 % region "
                    f"{fixed(r['q95'], 2)} sigma "
                    f"({fixed(r['q95'] * r['a_km'], 0)} x {fixed(r['q95'] * r['b_km'], 0)} km); "
                    f"nearest known site {_site(r['nearest'])}."
                )
                continue
            add(
                f"- {r['label']}: latitude {fixed(r['lat'], 4)}, longitude {fixed(r['lon'], 4)}; "
                f"nearest known site {_site(r['nearest'])}."
            )
    if md:
        if md.get("not_modelled"):
            add("")
            add(f"The modern position is not covered by the model: {md['not_modelled']}.")
        if md.get("nearest"):
            add("")
            add("## Known sites nearest to the modern position (identified Ptolemy places)")
            for s in md["nearest"]:
                add(f"- {_site(s)}")
        cand = md.get("candidates")
        if cand:
            add("")
            add(
                "## Result 2: candidate Ptolemy entries for the modern position "
                f"(method: {cand['label']}; search space: {cand['space']})"
            )
            if paper:
                add(
                    "Each catalogue entry was converted with the method; entries are ranked by "
                    "the Mahalanobis distance d of the site from the entry's predicted position "
                    "under its zone covariance (in sigma units). P = exp(-d^2/2) is 1 at the "
                    "prediction, about 0.3 on the boundary of the 68 % region and 0.011 at "
                    "3 sigma; 'its 68 % / 95 % region' = the entry's conformal regions."
                )
            else:
                add(
                    "Each catalogue entry was converted with the method; entries are ranked by "
                    "distance to the site divided by the entry's own error scale. d = Mahalanobis "
                    "distance of the site from the entry's predicted position under the method's "
                    "covariance ellipse (in sigma units); 'its 68 % / 95 % region' = the method's "
                    "conformal regions."
                )
            for r in cand["rows"]:
                ident = (
                    f"identified as {r['identification']}"
                    + (f" <{r['pleiades_url']}>" if r["pleiades_url"] else "")
                    if r["identified"]
                    else "not identified"
                )
                if paper:
                    add(
                        f"{r['rank']}. {r['name']} [{r['catalogue_id']}, {r['province']}, "
                        f"{r['feature_type'].replace('_', ' ')}]: Ptolemy {r['ptol_lon_text']} / "
                        f"{r['ptol_lat_text']} ({r['recension']}); predicted at "
                        f"{fixed(r['pred_lat'], 4)}, {fixed(r['pred_lon'], 4)}; "
                        f"{fixed(r['distance_km'], 0)} km from the site, d = "
                        f"{fixed(r['d_sigma'], 2)} sigma, P = {fixed(r['P'], 3)}, "
                        f"{_regions_text(r)}; {ident}."
                    )
                    continue
                add(
                    f"{r['rank']}. {r['name']} [{r['catalogue_id']}, {r['province']}, "
                    f"{r['feature_type'].replace('_', ' ')}]: Ptolemy {r['ptol_lon_text']} / "
                    f"{r['ptol_lat_text']} ({r['recension']}); predicted at "
                    f"{fixed(r['pred_lat'], 4)}, {fixed(r['pred_lon'], 4)}; "
                    f"{fixed(r['distance_km'], 0)} km from the site, d = "
                    f"{fixed(r['d_sigma'], 2)} sigma, "
                    f"{_regions_text(r)}; {ident}."
                )
        inv = md.get("inverse")
        if inv:
            add("")
            add("## Result 3: literal inverse (where Ptolemy would have put the modern position)")
            add(
                "Map of the paper solved for Ptolemy's coordinates; the range is the 95 % region "
                "carried back through the map (approximate)."
                if paper
                else "Affine map solved for Ptolemy's coordinates, without the terrain prior; the "
                "range is the 95 % region (as a circle of the same area) carried back through the "
                "map (approximate)."
            )
            for r in inv:
                add(
                    f"- {r['label']} ({r['where']}): longitude {fixed(r['ptol_lon'], 2)} "
                    f"({ptolemy_text(r['ptol_lon'])}) +/- {fixed(r['pm_lon'], 2)}, latitude "
                    f"{fixed(r['ptol_lat'], 2)} ({ptolemy_text(r['ptol_lat'])}) +/- "
                    f"{fixed(r['pm_lat'], 2)} degrees."
                )
    add("")
    add("## Sources")
    add(
        "- Ptolemaic coordinates and catalogue numbers (book.chapter.section.entry): Grasshoff, "
        "G. & Defaux, O. (2019), Catalog of Ptolemy's Geography, main books, Zenodo, "
        "doi:10.5281/zenodo.3585758."
    )
    add(
        "- Identifications: Hotham, T. (2026), Ptolemy's world, measured, "
        "https://github.com/Tristan-Hotham/ptolemy (doi:10.5281/zenodo.23882603); Pleiades "
        "gazetteer, https://pleiades.stoa.org (links above)."
    )
    add(
        "- Model and calculator: Romera, J.M., Alvarez, I., Picon, A. (2026), "
        "Assessing the positional uncertainty of Ptolemy's Hispania: calibrated error ellipses, "
        "arXiv:2612.16494, https://doi.org/10.48550/arXiv.2612.16494; "
        "software: https://github.com/samtzai/roman_cities."
    )
    add("")
    add("## Question")
    add(ctx.get("question") or default_question(ctx))
    return "\n".join(lines)


def default_question(ctx: dict[str, Any]) -> str:
    if ctx.get("modern") and ctx["modern"].get("candidates"):
        return (
            "Using only the data above, which of these Ptolemy entries could plausibly be the "
            "ancient name of the site at the modern position, how strong is each case, and "
            "what should I check to confirm or reject them?"
        )
    return (
        "Using only the data above, where did this place most plausibly lie, how uncertain is "
        "that, and what should I check to identify it?"
    )


def prompt_links(prompt: str) -> dict[str, str]:
    """Prefilled chatgpt.com / claude.ai links, only when they are short enough."""
    from urllib.parse import quote

    q = quote(prompt, safe="-_.!~*'()")
    out = {}
    for name, base in (
        ("chatgpt", "https://chatgpt.com/?q="),
        ("claude", "https://claude.ai/new?q="),
    ):
        if len(base) + len(q) <= PROMPT_URL_MAX:
            out[name] = base + q
    return out


# ----------------------------------------------------------------------------- mixin
class CandidateTools:
    """
    Candidate finder, inverse and prompt on top of ``Calculator`` / ``EmpireCalculator``
    (they provide ``methods``, ``places``, ``models``, ``_radii`` and the hooks below).
    """

    folder = None
    _catalogue: CandidateCatalogue | None = None
    empire = False

    # -- data
    @property
    def catalogue(self) -> CandidateCatalogue:
        """``candidates.json`` next to ``models.json`` (loaded on first use)."""
        if self._catalogue is None:
            import json
            from pathlib import Path

            folder = Path(self.folder) if self.folder else self.default_dir()
            path = folder / "candidates.json"
            if not path.exists():
                raise FileNotFoundError(f"{path} not found; run `dvc repro` of the export stage")
            self._catalogue = CandidateCatalogue(json.loads(path.read_text(encoding="utf-8")))
        return self._catalogue

    def method_label(self, mid: str) -> str:
        m = self.methods[mid]
        if self.empire:
            names = {
                "global": "One map for the empire",
                "region": "One map per region",
                "province_pooled": "Per province, pooled",
            }
            return names.get(m["cell"]["model"], m["label"]) + (
                " + terrain prior" if m.get("prior") else ""
            )
        return m["label"][0].upper() + m["label"][1:]

    def known_pleiades(self, i: int) -> str:
        """Pleiades URL of known place ``i`` (via its catalogue entry), or ''."""
        e = self.catalogue.entries
        hit = e.index[e.known.to_numpy() == i]
        return pleiades_url(e.pleiades.iloc[hit[0]]) if len(hit) else ""

    def nearest_known(self, lat: float, lon: float, n: int = 1, skip: int = -1) -> list[dict]:
        from .calculator import haversine_km

        d = haversine_km(lat, lon, self.places.lat.to_numpy(float), self.places.lon.to_numpy(float))
        if skip >= 0:
            d[skip] = np.inf
        idx = np.argsort(d, kind="stable")[:n]
        return [
            {
                "name": self.places.name.iloc[i],
                "km": float(d[i]),
                "pleiades": self.known_pleiades(int(i)),
                "index": int(i),
            }
            for i in idx
        ]

    # -- candidate finder
    def find_candidates(
        self,
        lat: float,
        lon: float,
        method: str = "best",
        n: int = 10,
        types: str = "sites",
    ) -> pd.DataFrame:
        """
        Ptolemy entries whose converted position is compatible with a modern site (see the module
        doc): rank, catalogue id, name, province, Ptolemy's coordinates (decimal and in fractions),
        predicted position, distance, 80 / 90 % radii, distance / r90, smallest level, inside 80 /
        90 %, and the current identification with its Pleiades link when there is one.
        """
        return self.catalogue.find(lat, lon, self.methods[method], n, types)

    # -- modern-frame rule
    def assign_modern(self, lat: float, lon: float, exclude: int = -1) -> dict[str, Any]:
        """Province (and region) of a modern point: majority of its 5 nearest known places."""
        k = int(self.catalogue.data["rule_modern"]["k"])
        ref = self._modern_reference()
        j = modern_vote(lat, lon, ref["lat"], ref["lon"], ref["province"], k, exclude)
        return {
            "region": ref["region"][j],
            "province": ref["province"][j],
            "modelled": ref["why"][j] < 0,
            "why": int(ref["why"][j]),
        }

    def _modern_reference(self) -> dict[str, list]:
        n = len(self.places)
        return {
            "lat": self.places.lat.tolist(),
            "lon": self.places.lon.tolist(),
            "province": self.places.province.tolist(),
            "region": [None] * n,
            "why": [-1] * n,
        }

    # -- literal inverse
    def _affine_parts(self, m: dict[str, Any], lat: float, lon: float, a: dict[str, Any]):
        """``(P, offset, target, centre, (sx, sy) per km)`` of the forward map of method ``m``."""
        coef = np.asarray(m["provinces"].get(a["province"], m["global"]), float)
        p = np.array([[coef[2, 1], coef[1, 1]], [coef[2, 0], coef[1, 0]]])
        off = np.array([coef[0, 1], coef[0, 0]])
        sx = 1.0 / (KM_PER_DEG_LAT * math.cos(math.radians(lat)))
        return p, off, np.array([lon, lat]), (10.0, 40.0), (sx, 1.0 / KM_PER_DEG_LAT)

    def _inverse_radius(self, m: dict[str, Any], region=None) -> float:
        """Radius (km) of the circle with the area of the method's 95 % region."""
        from .method_ellipse import ellipse_of

        e = ellipse_of(m, region)
        return float(e["q95"] * math.sqrt(e["a_km"] * e["b_km"])) if e else float("nan")

    def inverse(
        self,
        lat: float,
        lon: float,
        methods: list[str] | None = None,
        province: str | None = None,
        region: str | None = None,
    ) -> pd.DataFrame:
        """
        Literal inverse: where Ptolemy would have put a modern position, per method (affine
        part only, no terrain prior). Columns: province (and region), ``ptol_lon``,
        ``ptol_lat``, the same in Ptolemy's fractions, the radius (km) of a circle with the area of
        the method's 95 % region and
        its image as an ellipse in degrees (``pm_lon``, ``pm_lat`` half-widths, semi-axes,
        angle).
        """
        a = self._inverse_assignment(lat, lon, province, region)
        rows = []
        for mid in methods or list(self.methods):
            m = self.methods[mid]
            rec: dict[str, Any] = {"method": mid, "region": a["region"], "province": a["province"]}
            rec["modelled"] = bool(a["modelled"])
            if not a["modelled"]:
                rows.append(rec)
                continue
            p, off, target, centre, (sx, sy) = self._affine_parts(m, lat, lon, a)
            v = solve2(p, target - off)
            plon, plat = float(v[0] + centre[0]), float(v[1] + centre[1])
            r95 = self._inverse_radius(m, a["region"])
            rec.update(ptol_lon=plon, ptol_lat=plat, radius_95=r95)
            rec.update(ellipse(inv2(p), r95 * sx, r95 * sy))
            rec["ptol_lon_text"], rec["ptol_lat_text"] = ptolemy_text(plon), ptolemy_text(plat)
            rows.append(rec)
        return pd.DataFrame(rows)

    def _inverse_assignment(self, lat, lon, province, region) -> dict[str, Any]:
        if province:
            return {
                "region": None,
                "province": province,
                "modelled": True,
                "why": -1,
                "how": "hand",
            }
        return {**self.assign_modern(lat, lon), "how": "rule"}

    # -- prompt
    def prompt_context(
        self,
        ptolemy: tuple[float, float] | None = None,
        modern: tuple[float, float] | None = None,
        methods: list[str] | None = None,
        prior: bool = True,
        name: str = "",
        question: str = "",
        candidate_method: str = "best",
        n: int = 10,
        types: str = "sites",
    ) -> dict[str, Any]:
        """
        Everything the prompt needs for a query: ``ptolemy`` = (lon, lat) for the forward
        conversion, ``modern`` = (lat, lon) for the candidate finder and the inverse.
        """
        ids = methods or list(self.methods)
        ctx: dict[str, Any] = {
            "area": self._area_text(),
            "n_known": len(self.places),
            "methods": [
                {
                    "label": self.method_label(mid),
                    "mae_km": self.methods[mid]["loo_metrics"].get("mae_km"),
                    "cov68": ellipse_coverage(self.methods[mid])[0],
                    "cov95": ellipse_coverage(self.methods[mid])[1],
                }
                for mid in ids
            ],
            "prior_on": bool(prior),
            "name": name,
            "question": question,
            "forward": None,
            "modern": None,
        }
        if ptolemy is not None:
            ctx["forward"] = self._forward_context(float(ptolemy[0]), float(ptolemy[1]), ids, prior)
        if modern is not None:
            lat, lon = float(modern[0]), float(modern[1])
            md: dict[str, Any] = {"lat": lat, "lon": lon, "not_modelled": None}
            md["nearest"] = [
                {k: s[k] for k in ("name", "km", "pleiades")}
                for s in self.nearest_known(lat, lon, 3)
            ]
            a = self.assign_modern(lat, lon)
            if not a["modelled"]:
                md["not_modelled"] = self._not_modelled_text(a)
            else:
                c = self.find_candidates(lat, lon, candidate_method, n, types)
                md["candidates"] = {
                    "label": self.method_label(candidate_method),
                    "space": "settlements and ports" if types == "sites" else "all point features",
                    "rows": candidate_rows(c),
                }
                inv = self.inverse(lat, lon, ids)
                md["inverse"] = [
                    {
                        "label": self.method_label(r["method"]),
                        "where": self._where_text(r["region"], r["province"]),
                        "ptol_lon": r["ptol_lon"],
                        "ptol_lat": r["ptol_lat"],
                        "pm_lon": r["pm_lon"],
                        "pm_lat": r["pm_lat"],
                    }
                    for r in inv.to_dict("records")
                ]
            ctx["modern"] = md
        return ctx

    def llm_prompt(self, **kwargs) -> str:
        """The "Ask an LLM" prompt of the page for the same query (see ``prompt_context``)."""
        return build_prompt(self.prompt_context(**kwargs))

    def _area_text(self) -> str:
        return "Roman Hispania (Baetica, Lusitania, Tarraconensis)"

    def _where_text(self, region, province) -> str:
        return str(province)

    def _not_modelled_text(self, a: dict[str, Any]) -> str:
        return "outside the area of the model"

    def _forward_context(self, plon: float, plat: float, ids: list[str], prior: bool) -> dict:
        res = self.predict_one(plon, plat, ids, prior)
        fw = {
            "ptol_lon": plon,
            "ptol_lat": plat,
            "province": res.province.iloc[0],
            "region_name": None,
            "how": "automatic: majority of the 5 nearest known places in Ptolemy's frame",
            "not_modelled": None,
            "results": [],
        }
        for r in res.to_dict("records"):
            near = self.nearest_known(r["pred_lat"], r["pred_lon"], 1)[0]
            fw["results"].append(
                {
                    "label": self.method_label(r["method"]),
                    "lat": r["pred_lat"],
                    "lon": r["pred_lon"],
                    **{k: r[k] for k in ("a_km", "b_km", "azimuth_deg", "q68", "q95")},
                    "nearest": {k: near[k] for k in ("name", "km", "pleiades")},
                }
            )
        return fw


def _regions_text(r: dict[str, Any]) -> str:
    """'inside its 68 % region' / 'outside its 68 % region, inside its 95 % region' / ..."""
    if r["in68"]:
        return "inside its 68 % region"
    if r["in95"]:
        return "outside its 68 % region, inside its 95 % region"
    return "outside its 95 % region"


def _isnan_val(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def ellipse_coverage(method: dict[str, Any]) -> tuple[float | None, float | None]:
    """Leave-one-out coverage of the 68 % and 95 % conformal regions of a circle method
    (Empire: pooled over the regions, weighted by their places)."""
    ell = method.get("ellipse")
    if not ell:
        return None, None
    recs = list(ell["regions"].values()) if "regions" in ell else [ell]
    n = sum(e["n"] for e in recs)
    return (sum(e["cov_68"] * e["n"] for e in recs) / n,
            sum(e["cov_95"] * e["n"] for e in recs) / n)  # fmt: skip


def candidate_rows(c: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows of ``find_candidates`` as plain dicts for the prompt."""
    keys = (
        "rank", "catalogue_id", "name", "province", "feature_type", "ptol_lon_text",
        "ptol_lat_text", "recension", "pred_lat", "pred_lon", "distance_km", "d_sigma",
        "in68", "in95", "identified", "identification", "pleiades_url",
    )  # fmt: skip
    out = []
    for r in c.to_dict("records"):
        rec = {k: r[k] for k in keys}
        rec["in68"], rec["in95"] = bool(rec["in68"]), bool(rec["in95"])
        out.append(rec)
    return out
