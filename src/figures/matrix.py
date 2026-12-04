"""Figure 5: the experiment matrix at a glance (error of every core cell vs the baseline)."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

from src.figures.basemap import INK, OI, _save
from src.figures.clear import _frame

ROWS = [("d0_98", "none"), ("d0_98", "robust_z"), ("d1_241", "none"), ("d1_241", "robust_z")]
ROW_LABELS = {
    ("d0_98", "none"): "98 cities",
    ("d0_98", "robust_z"): "98 cities\n+ cleaning",
    ("d1_241", "none"): "241 places",
    ("d1_241", "robust_z"): "241 places\n+ cleaning",
}
COLS = [(m, p) for p in ("none", "prior") for m in ("linear", "province", "province_pooled")]
MODEL_LABELS = {
    "linear": "linear",
    "province": "per\nprovince",
    "province_pooled": "per prov.\npooled",
}


def fig_matrix(summary: pd.DataFrame, tests: pd.DataFrame, best: dict[str, Any], out_dir):
    s = summary[(summary.group == "experiments") & (summary.eval_set == "E98")]
    t = tests.set_index(["split", "data", "model", "cleaning", "post"]) if len(tests) else None
    base = best["baseline"]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.2), gridspec_kw={"wspace": 0.12})
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-8.0, vmax=8.0)
    cmap = plt.get_cmap("RdBu_r")
    for ax, split in zip(axes, ("random", "spatial"), strict=True):
        b = s[
            (s.split == split)
            & (s.data == base["data"])
            & (s.model == base["model"])
            & (s.cleaning == base["cleaning"])
            & (s.post == base["post"])
        ].mae_km.iloc[0]
        for i, (data, clean) in enumerate(ROWS):
            for j, (model, post) in enumerate(COLS):
                r = s[
                    (s.split == split)
                    & (s.data == data)
                    & (s.cleaning == clean)
                    & (s.model == model)
                    & (s.post == post)
                ]
                if r.empty:
                    continue
                mae = float(r.mae_km.iloc[0])
                d = mae - b
                ax.add_patch(Rectangle((j, i), 1, 1, fc=cmap(norm(d)), ec="white", lw=1.5))
                star = ""
                key = (split, data, model, clean, post)
                if t is not None and key in t.index and bool(t.loc[key, "significant"]):
                    star = "*"
                is_base = (data, model, clean, post) == (
                    base["data"],
                    base["model"],
                    base["cleaning"],
                    base["post"],
                )
                txt = f"{mae:.1f}\n" + ("baseline" if is_base else f"{d:+.1f}{star}")
                ax.text(j + 0.5, i + 0.5, txt, ha="center", va="center", fontsize=7.5, color=INK)
                is_best = split == "spatial" and all(
                    best["best"][k] == v
                    for k, v in {
                        "data": data,
                        "model": model,
                        "cleaning": clean,
                        "post": post,
                    }.items()
                )
                if is_best:
                    ax.add_patch(
                        Rectangle(
                            (j + 0.04, i + 0.04), 0.92, 0.92, fc="none", ec=OI["blue"], lw=2.2
                        )
                    )
        ax.set_xlim(0, len(COLS))
        ax.set_ylim(len(ROWS), 0)
        ax.set_xticks(np.arange(len(COLS)) + 0.5)
        ax.set_xticklabels([MODEL_LABELS[m] for m, _ in COLS], fontsize=7)
        ax.set_yticks(np.arange(len(ROWS)) + 0.5)
        ax.set_yticklabels([ROW_LABELS[r] for r in ROWS], fontsize=7.5)
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.axvline(3, color=INK, lw=0.8)
        ax.text(1.5, -0.12, "no prior", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.text(
            4.5, -0.12, "+ terrain prior", ha="center", va="bottom", fontsize=7.5, fontweight="bold"
        )
        ax.set_title(
            f"{split.capitalize()} CV (baseline {b:.1f} km)", loc="left", fontsize=9, pad=16
        )
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.01, extend="both")
    cb.set_label("difference vs baseline (km); blue = better")
    _frame(
        fig,
        "Every experiment in one picture",
        "Mean held-out error on the 98 cities (km) and its difference with the baseline "
        "(linear map on the 98 cities).",
        "* = significant after Holm correction (paired Wilcoxon per city, errors averaged over the "
        "5 repeats). Blue box = best method, chosen automatically as the lowest spatial-CV error. "
        "Cleaning = confident learning inside each training fold (robust z of out-of-fold "
        "errors > 3, dropped).",
    )
    return _save(fig, out_dir, "5_experiment_matrix")
