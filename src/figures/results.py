"""
Figure 3: how good is each method? Two bars per method: leave-one-out and spatial CV.

* leave-one-out = a new city in an area where other cities are known (interpolation);
* spatial blocks = an area with no known cities (extrapolation), the honest test for finding a
  site far from the known ones.

Errors are measured on the original 98 cities. ``*`` = better than the baseline after Holm
correction (paired Wilcoxon per city).
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

from src.figures.basemap import INK, OI, _save
from src.figures.clear import _frame

COLORS = {"loo": OI["blue"], "spatial": OI["orange"]}
SPLIT_LABEL = {
    "loo": "new city in a known area (leave-one-out)",
    "spatial": "area with no known cities (spatial blocks)",
}
MODEL_LABEL = {"linear": "one linear map", "province_pooled": "map per province"}
DATA_LABEL = {"d0_98": "98 cities", "d1_241": "241 places"}
XMAX = 110


def _name(r) -> str:
    return f"{MODEL_LABEL[r.model]}, {DATA_LABEL[r.data]}" + (
        ", terrain prior" if r.post == "prior" else ""
    )


def fig_results(summary: pd.DataFrame, tests: pd.DataFrame, best: dict[str, Any], out_dir):
    s = summary[summary.eval_set == "E98"]
    fitted = s[s.data != "raw"]
    t = tests.set_index(["split", "data", "model", "post"])
    cells = (
        fitted[fitted.split == "spatial"]
        .sort_values(["data", "model", "post"], ascending=[False, True, True])
        .reset_index(drop=True)
    )
    tags = {
        tuple(best[n][c] for c in ("data", "model", "post")): v
        for n, v in (
            ("best", "auto-best"),
            ("recommended", "recommended"),
            ("baseline", "baseline"),
        )
    }
    raw = s[s.data == "raw"].set_index("split")
    fig, ax = plt.subplots(figsize=(10.5, 0.62 * len(cells) + 1.6))
    h = 0.36
    for i, r in cells.iterrows():
        y = len(cells) - 1 - i
        tag = tags.get((r.data, r.model, r.post))
        for j, split in enumerate(("loo", "spatial")):
            m = s[
                (s.split == split) & (s.data == r.data) & (s.model == r.model) & (s.post == r.post)
            ]
            m = m.iloc[0]
            yy = y + (0.19 if j == 0 else -0.19)
            ax.barh(yy, m.mae_km, height=h, color=COLORS[split], zorder=3, alpha=1 if tag else 0.7)
            star = ""
            key = (split, r.data, r.model, r.post)
            if key in t.index and bool(t.loc[key, "significant"]):
                star = "*"
            ax.text(
                m.mae_km - 1.5,
                yy,
                f"{m.mae_km:.1f}{star}",
                ha="right",
                va="center",
                fontsize=7.5,
                color="white",
                fontweight="bold",
                zorder=4,
            )
            ax.text(
                m.mae_km + 1.5,
                yy,
                f"R² {m.r2_km:.3f}   90 %: {m.p90_km:.0f} km",
                ha="left",
                va="center",
                fontsize=6.5,
                color="#555555",
                zorder=4,
            )
        if tag:
            ax.text(
                XMAX,
                y,
                tag,
                ha="right",
                va="center",
                fontsize=8,
                fontweight="bold",
                color=OI["blue"] if tag != "baseline" else INK,
            )
    ax.set_yticks(range(len(cells)))
    ax.set_yticklabels([_name(r) for _, r in cells.iloc[::-1].iterrows()], fontsize=8)
    ax.set_xlim(0, XMAX)
    ax.set_ylim(-0.6, len(cells) - 0.4)
    ax.set_xlabel("average error on the 98 cities (km)")
    ax.grid(axis="x", color="#e5e5e5", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=c, label=SPLIT_LABEL[k]) for k, c in COLORS.items()
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        fontsize=7.5,
    )
    _frame(
        fig,
        "How much error is left?",
        f"Average distance between the predicted and the real site; Ptolemy's raw numbers are "
        f"{raw.mae_km.mean():,.0f} km off (not drawn).",
        "Each city is predicted by a map that never saw it. Blue: leave-one-out (every city held "
        "out once). Orange: whole regions held out (5-fold over k-means blocks, mean of 5 "
        "repeats). R² = share of the variance of the real positions (km) explained. * = better "
        "than the baseline after Holm correction. When a new city falls among known ones more "
        "data, the terrain prior and province maps all help a little; for a region with no known "
        "cities no method beats the baseline significantly, so we recommend the simple linear map "
        "with the terrain prior and keep the province maps as a comparison.",
    )
    return _save(fig, out_dir, "3_how_good")
