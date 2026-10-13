"""Original manuscript plotting style, retained for figure reproduction."""
from __future__ import annotations
from typing import Any
import matplotlib as mpl
import matplotlib.colors as mcolors

TEX_PT_PER_INCH = 72.27
COLUMN_WIDTH_PT = 252.0
TEXT_WIDTH_PT = 516.0

#: Figure widths in inches. Author at these; never scale in LaTeX.
WIDTH_IN = {
    "single": COLUMN_WIDTH_PT / TEX_PT_PER_INCH,   # 3.4869 in
    "double": TEXT_WIDTH_PT / TEX_PT_PER_INCH,     # 7.1400 in
}

#: Default height/width ratio. 0.68 keeps a single-column panel under ~2.4 in,
#: which is about a fifth of a column and leaves room for text.
DEFAULT_RATIO = 0.68

# --------------------------------------------------------------------------
# Semantic colors (PLAN.md section 6A)
# --------------------------------------------------------------------------
COLORS: dict[str, str] = {
    "recorded": "#6E6E6E",       # neutral gray: recorded / reference data
    "unconditional": "#0072B2",  # Okabe-Ito blue: unguided model samples
    "guided": "#D55E00",         # Okabe-Ito vermillion: guided model samples
    "target": "#009E73",         # Okabe-Ito bluish green: runway, tube, accepted
    "violation": "#B2182B",      # crimson: constraint violations, failures
    "neutral_dark": "#2B2B2B",   # axes, text, annotation
    "neutral_light": "#C9C9C9",  # grid, minor structure
}

def lighten(color: str, amount: float = 0.55) -> tuple[float, float, float]:
    """Blend ``color`` toward white --- the uncertainty shade of its series.

    ``amount`` is the fraction of white: 0 returns the color, 1 returns white.
    """
    if not 0.0 <= amount <= 1.0:
        raise ValueError(f"amount must be in [0, 1], got {amount}")
    r, g, b = mcolors.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)

def figsize(width: str = "single", ratio: float = DEFAULT_RATIO,
            height_in: float | None = None) -> tuple[float, float]:
    """Figure size in inches at final paper width.

    ``width`` is ``"single"`` or ``"double"``.  Give ``height_in`` to set the
    height directly; otherwise it is ``ratio`` times the width.
    """
    if width not in WIDTH_IN:
        raise KeyError(f"width must be one of {sorted(WIDTH_IN)}, got {width!r}")
    w = WIDTH_IN[width]
    return (w, height_in if height_in is not None else w * ratio)


RC: dict[str, Any] = {
    # --- fonts: embedded TrueType, never Type 3 -------------------------
    "font.family": "serif",
    "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",

    # --- sizes: chosen against a 10 pt body / 8 pt caption --------------
    "font.size": 8.0,
    "axes.titlesize": 8.0,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.0,
    "ytick.labelsize": 7.0,
    "legend.fontsize": 7.0,
    "figure.titlesize": 9.0,

    # --- axes -----------------------------------------------------------
    "axes.edgecolor": COLORS["neutral_dark"],
    "axes.labelcolor": COLORS["neutral_dark"],
    "text.color": COLORS["neutral_dark"],
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.prop_cycle": mpl.cycler(color=[
        COLORS["recorded"], COLORS["unconditional"], COLORS["guided"],
        COLORS["target"], COLORS["violation"]]),

    # --- grid: present but never competing with the data ----------------
    "grid.color": COLORS["neutral_light"],
    "grid.linewidth": 0.4,
    "grid.alpha": 0.7,

    # --- ticks ----------------------------------------------------------
    "xtick.color": COLORS["neutral_dark"],
    "ytick.color": COLORS["neutral_dark"],
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.direction": "out",
    "ytick.direction": "out",

    # --- lines and markers ----------------------------------------------
    "lines.linewidth": 1.0,
    "lines.markersize": 3.0,
    "lines.markeredgewidth": 0.6,
    "patch.linewidth": 0.6,

    # --- legend: no frame, it eats space in a 3.5 in column -------------
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.columnspacing": 1.0,
    "legend.labelspacing": 0.3,
    "legend.borderaxespad": 0.3,

    # --- figure and output ----------------------------------------------
    "figure.figsize": figsize("single"),
    "figure.dpi": 150,
    "savefig.dpi": 400,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    # bbox="tight" would trim the page to the ink and silently change the
    # figure width; constrained_layout already handles the padding, and the
    # output width must stay exactly \columnwidth.
    "savefig.bbox": "standard",
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
}


def use_style(backend: str = "Agg") -> None:
    """Apply the shared style globally. Call once at the top of a figure script.

    The backend is switched to Agg by default.  This is not cosmetic: the macOS
    interactive backend rounds the figure to whole screen pixels, so a figure
    requested at 3.4869 in is written to PDF at 3.4867 in.  That is only 0.02 pt,
    but it means the page size depends on which machine drew it, and the whole
    point of authoring at exactly \\columnwidth is that it does not.  Agg also
    matches the headless cluster environment.  Pass ``backend=None`` to leave the
    current backend alone.
    """
    if backend is not None:
        mpl.use(backend, force=True)
    mpl.rcParams.update(RC)

def save(fig, path, formats=("pdf", "png")) -> list:
    """Save a figure as vector PDF for the paper and a PNG preview.

    PLAN.md section 6A: "Generate vector PDF for the paper and a high-resolution
    PNG preview."  ``path`` is given without an extension.
    """
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        out = p.with_suffix(f".{fmt}")
        fig.savefig(out, format=fmt)
        written.append(out)
    return written
