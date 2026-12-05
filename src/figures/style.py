"""
The two looks of every figure, rendered from the same data and the same plotting code.

* ``slides`` - the informative look (titles, subtitles, captions and annotations inside the
  figure, shaded relief, wide canvas): for presentations and the README.
* ``paper``  - journal style (Elsevier / JAS artwork): true final size (single column or double
  column, ``figures.paper`` in ``params.yaml``), 7-8 pt sans-serif, 0.5-0.75 pt lines, no titles
  or text boxes inside the figure (that goes in the caption), bold panel labels (a), (b)...,
  colour-blind safe colours, white background, plain coastline and light province outlines,
  compact frameless legends, vector PDF with embedded TrueType fonts + 600 dpi PNG.

The figure functions ask the active style (``current()``) for sizes and switches; ``use_style``
activates one (and its matplotlib rcParams) for a block.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import matplotlib.pyplot as plt

MM = 1 / 25.4  # inches per millimetre

SANS = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]

SLIDES_RC: dict[str, Any] = {
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.6,
    "legend.fontsize": 7,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#cccccc",
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "savefig.dpi": 300,
    "figure.dpi": 100,
}


def paper_rc(font_pt: float = 7.0) -> dict[str, Any]:
    return {
        "font.family": "sans-serif",
        "font.sans-serif": SANS,
        "font.size": font_pt,
        "axes.titlesize": font_pt + 1,
        "axes.titleweight": "normal",
        "axes.labelsize": font_pt,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": font_pt,
        "ytick.labelsize": font_pt,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.linewidth": 0.75,
        "lines.markersize": 3,
        "patch.linewidth": 0.5,
        "legend.fontsize": font_pt,
        "legend.frameon": False,
        "legend.handlelength": 1.4,
        "legend.handletextpad": 0.4,
        "legend.borderaxespad": 0.3,
        "legend.labelspacing": 0.3,
        "legend.columnspacing": 1.0,
        "mathtext.default": "regular",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 600,
        "figure.dpi": 100,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }


@dataclass(frozen=True)
class FigStyle:
    """Switches and sizes of one look; ``sizes`` maps a figure name to (width, height) inches."""

    name: str
    rc: dict[str, Any]
    sizes: dict[str, tuple[float, float]]
    paper: bool = False
    dpi: int = 300
    font_pt: float = 8.0
    formats: tuple[str, ...] = ("png", "pdf")
    lw: float = 1.0  # line-width scale of map overlays
    extra: dict[str, Any] = field(default_factory=dict)

    def size(self, name: str) -> tuple[float, float]:
        return self.sizes[name]

    # ---------------------------------------------------------------- text inside figures
    def frame(self, fig, title: str, subtitle: str, caption: str) -> None:
        """Title, subtitle and caption around the axes - slides only (paper: in the caption)."""
        if self.paper:
            return
        from src.figures.clear import _frame

        _frame(fig, title, subtitle, caption)

    def panel(self, ax, letter: str | None, title: str, **kw) -> None:
        """Slides: the descriptive panel title. Paper: only a bold panel label, top left."""
        if not self.paper:
            ax.set_title(title, loc="left", **kw)
            return
        if letter:
            panel_label(ax, letter, self.font_pt + 1)


def panel_label(ax, letter: str, size: float = 8.0) -> None:
    ax.text(
        0.0,
        1.0,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=size,
        fontweight="bold",
    )


SLIDES_SIZES = {
    "0_the_data": (8.2, 7.0),
    "1_the_problem": (11.0, 4.4),
    "2_the_correction": (16.5, 5.4),
    "2b_the_grid": (16.5, 5.4),
    "3_how_good": (10.0, 0.45 * 8 + 1.6),
    "4_confidence": (13.0, 5.6),
    "4_calibration": (5.5, 5.6),
    "5_residuals": (13.5, 5.6),
}


def make_style(name: str, paper_params: dict[str, Any] | None = None) -> FigStyle:
    """``slides`` or ``paper`` (``paper_params`` = ``figures.paper`` of ``params.yaml``)."""
    if name == "slides":
        return FigStyle("slides", SLIDES_RC, SLIDES_SIZES)
    if name != "paper":
        raise ValueError(f"unknown figure style {name!r}")
    p = {"single_mm": 88.0, "double_mm": 183.0, "dpi": 600, "font_pt": 7.0}
    p.update(paper_params or {})
    one, two = p["single_mm"] * MM, p["double_mm"] * MM
    sizes = {  # heights fit the content; the saved file is cropped to its white margin
        "0_the_data": (one, one * 1.0),
        "1_the_problem": (two, two * 0.40),
        "2_the_correction": (two, two * 0.32),
        "2b_the_grid": (two, two * 0.315),
        "3_how_good": (one, one * 0.62),
        "4_confidence": (two, two * 0.47),
        "4_calibration": (one, one * 0.72),
        "5_residuals": (two, two * 0.40),
    }
    return FigStyle(
        "paper", paper_rc(p["font_pt"]), sizes, paper=True, dpi=int(p["dpi"]),
        font_pt=float(p["font_pt"]), lw=0.6,
    )  # fmt: skip


_CURRENT: list[FigStyle] = [make_style("slides")]


def current() -> FigStyle:
    return _CURRENT[-1]


@contextmanager
def use_style(style: FigStyle) -> Iterator[FigStyle]:
    _CURRENT.append(style)
    try:
        with plt.rc_context(style.rc):
            yield style
    finally:
        _CURRENT.pop()
