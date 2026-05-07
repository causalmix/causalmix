"""Shared Matplotlib typography for CausalMix paper figures."""

from __future__ import annotations

import os
from pathlib import Path

FONT_FAMILY = "serif"
FONT_SERIF = ["Times New Roman", "Times", "DejaVu Serif"]
MATH_FONTSET = "stix"

SUPTITLE_FONT = 14.0
TITLE_FONT = 11.5
AXIS_LABEL_FONT = 10.5
TICK_FONT = 9.5
LEGEND_FONT = 9.0
ANNOTATION_FONT = 8.5
SMALL_FONT = 7.5
CELL_FONT = 10.5
COLORBAR_LABEL_FONT = AXIS_LABEL_FONT
COLORBAR_TICK_FONT = TICK_FONT

COMPACT_TITLE_FONT = 9.0
COMPACT_TICK_FONT = 8.0
COMPACT_LEGEND_FONT = 8.5
COMPACT_ANNOTATION_FONT = 7.5

TITLE_WEIGHT = "bold"
TEXT_WEIGHT = "normal"

AXES_LINEWIDTH = 0.9
TICK_WIDTH = 0.8
TICK_LENGTH = 3.0


def ensure_mpl_config() -> None:
    """Set a writable Matplotlib cache directory before importing pyplot."""
    if os.getenv("MPLCONFIGDIR"):
        return
    mpl_dir = Path("/tmp") / f"matplotlib_{os.getuid()}"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)


def apply_paper_style(mpl) -> None:
    """Apply the shared paper typography and font-embedding settings."""
    mpl.rcParams.update(
        {
            "font.size": AXIS_LABEL_FONT,
            "font.family": FONT_FAMILY,
            "font.serif": FONT_SERIF,
            "axes.labelsize": AXIS_LABEL_FONT,
            "axes.titlesize": TITLE_FONT,
            "axes.titleweight": TITLE_WEIGHT,
            "xtick.labelsize": TICK_FONT,
            "ytick.labelsize": TICK_FONT,
            "legend.fontsize": LEGEND_FONT,
            "axes.linewidth": AXES_LINEWIDTH,
            "xtick.major.width": TICK_WIDTH,
            "ytick.major.width": TICK_WIDTH,
            "xtick.major.size": TICK_LENGTH,
            "ytick.major.size": TICK_LENGTH,
            "legend.framealpha": 0.0,
            "legend.edgecolor": "none",
            "legend.borderpad": 0.3,
            "legend.handlelength": 1.5,
            "figure.dpi": 300,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "mathtext.fontset": MATH_FONTSET,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
