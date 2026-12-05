"""
Figure 3: how good is each method? Leave-one-out error of every combination.

Leave-one-out = every city is predicted by a map fitted on all the other places, i.e. a *new
city in an area where other cities are known*. One bar per method (MAE), with the median and the
90th percentile marked, R² of the 2-D position, and ``*`` = better than the baseline after Holm
correction (paired Wilcoxon per city). Errors are measured on the original 98 cities.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.figures.basemap import INK, OI, _save, new_figure
from src.figures.style import current

MODEL_LABEL = {"linear": "one linear map", "province_pooled": "map per province"}
DATA_LABEL = {"d0_98": "98 cities", "d1_241": "241 places"}
TAG_COLORS = {"best": OI["blue"], "reference": OI["orange"], "baseline": INK}
XMAX = 150
SHORT_MODEL = {"linear": "Linear", "province_pooled": "Province"}
SHORT_DATA = {"d0_98": "98", "d1_241": "241"}


def _short(r) -> str:
    return f"{SHORT_MODEL[r.model]}, {SHORT_DATA[r.data]}" + (
        " + prior" if r.post == "prior" else ""
    )


def _paper(ax, cells, t, tags):
    """Paper look: mean (filled) and median (open) per method, minimal ink, * = Holm p < alpha."""
    y = range(len(cells))
    cols = [TAG_COLORS.get(tags.get((r.data, r.model, r.post)), "#7f7f7f")
            for _, r in cells.iterrows()]  # fmt: skip
    ax.hlines(y, cells.median_km, cells.mae_km, color="#c8c8c8", lw=0.5, zorder=1)
    ax.scatter(cells.mae_km, y, s=12, c=cols, lw=0, zorder=3, label="mean")
    ax.scatter(cells.median_km, y, s=12, fc="white", ec=cols, lw=0.6, zorder=3, label="median")
    names = []
    for _, r in cells.iterrows():
        key = (r.data, r.model, r.post)
        star = "*" if key in t.index and bool(t.loc[key, "significant"]) else ""
        names.append(_short(r) + star)
    ax.set_yticks(list(y))
    ax.set_yticklabels(names)
    ax.tick_params(axis="y", length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    lo = 5 * (min(cells.median_km.min(), cells.mae_km.min()) // 5)
    hi = 5 * (max(cells.median_km.max(), cells.mae_km.max()) // 5 + 1)
    ax.set_xlim(lo - 1, hi + 1)
    ax.set_ylim(-0.6, len(cells) - 0.4)
    ax.set_xlabel("Leave-one-out error, 98 curated cities (km)")
    ax.grid(axis="x", color="#ececec", lw=0.4, zorder=0)
    leg = ax.legend(loc="lower left", bbox_to_anchor=(1.0, 0.0), handletextpad=0.1,
                    borderaxespad=0.0)  # fmt: skip
    for h in leg.legend_handles:
        h.set_edgecolor("#7f7f7f")
        if h.get_label() == "mean":
            h.set_facecolor("#7f7f7f")


def _name(r) -> str:
    return f"{MODEL_LABEL[r.model]}, {DATA_LABEL[r.data]}" + (
        ", terrain prior" if r.post == "prior" else ""
    )


def fig_results(summary: pd.DataFrame, tests: pd.DataFrame, best: dict[str, Any], out_dir):
    s = summary[(summary.eval_set == "E98") & (summary.split == "loo")]
    cells = s[s.data != "raw"].sort_values("mae_km", ascending=False).reset_index(drop=True)
    t = tests.set_index(["data", "model", "post"])
    tags = {tuple(best[n][c] for c in ("data", "model", "post")): n for n in TAG_COLORS}
    raw = s[s.data == "raw"]
    st = current()
    fig = new_figure("3_how_good")
    ax = fig.add_subplot()
    if st.paper:
        _paper(ax, cells, t, tags)
        return _save(fig, out_dir, "3_how_good")
    for y, r in cells.iterrows():
        key = (r.data, r.model, r.post)
        tag = tags.get(key)
        col = TAG_COLORS.get(tag, "#9ab7d3")
        ax.barh(y, r.mae_km, height=0.62, color=col, zorder=3)
        ax.plot([r.median_km] * 2, [y - 0.31, y + 0.31], color="white", lw=1.6, zorder=4)
        ax.plot([r.p90_km], [y], marker="|", ms=11, mew=1.6, color=INK, zorder=4)
        star = "*" if key in t.index and bool(t.loc[key, "significant"]) else ""
        hp = t.loc[key, "holm_p"] if key in t.index else None
        p = (
            "reference of the tests"
            if hp is None
            else ("Holm p < 0.001" if hp < 0.001 else f"Holm p {hp:.3f}")
        )
        ax.text(
            r.mae_km - 1.5, y, f"{r.mae_km:.1f}{star}", ha="right", va="center", fontsize=8,
            color="white", fontweight="bold", zorder=5,
        )  # fmt: skip
        ax.text(
            r.p90_km + 2.5, y, f"R² {r.r2_km:.3f}   {p}", ha="left", va="center", fontsize=6.8,
            color="#555555", zorder=5,
        )  # fmt: skip
    ax.set_yticks(range(len(cells)))
    names = []
    for _, r in cells.iterrows():
        tag = tags.get((r.data, r.model, r.post))
        names.append(f"{tag.upper()}: {_name(r)}" if tag else _name(r))
    ax.set_yticklabels(names, fontsize=8)
    for tick, (_, r) in zip(ax.get_yticklabels(), cells.iterrows(), strict=True):
        tag = tags.get((r.data, r.model, r.post))
        if tag:
            tick.set_color(TAG_COLORS[tag])
            tick.set_fontweight("bold")
    ax.set_xlim(0, XMAX)
    ax.set_ylim(-0.6, len(cells) - 0.4)
    ax.set_xlabel("leave-one-out error on the 98 cities (km): bar = mean, white = median, | = 90 %")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    b = best["best_label"]
    st.frame(
        fig,
        "How much error is left? (a new city in an area with known cities)",
        f"Average distance between the predicted and the real site; Ptolemy's raw numbers are "
        f"{raw.mae_km.mean():,.0f} km off (not drawn). Best: {b}.",
        "Leave-one-out: each of the 98 cities is predicted by a map fitted on all the other "
        "places, so it measures a new site among known ones, not a region with no known places. "
        "R² = share of the variance of the real positions (km) explained. * = better than the "
        "baseline (one linear map, 98 cities) after Holm correction over the seven comparisons "
        "(paired Wilcoxon per city). Reference = one linear map for all Hispania with the "
        "terrain prior, the simple alternative.",
    )
    return _save(fig, out_dir, "3_how_good")
