#!/usr/bin/env python3
"""Create the paper methodology diagram from supplied trajectory panels."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from paper.style import COLORS, figsize, lighten, save, use_style

ASSET_DIR = Path(__file__).resolve().parent / "assets"
ASSETS = {
    "input_eham": ASSET_DIR / "input_eham.png",
    "input_lszh": ASSET_DIR / "input_lszh.png",
    "unconditional_eham": ASSET_DIR / "unconditional_eham.png",
    "unconditional_lszh": ASSET_DIR / "unconditional.png",
    "holding": ASSET_DIR / "holding_guided.png",
    "runway_overview": ASSET_DIR / "runway_guided_overview.png",
    "runway_closeup": ASSET_DIR / "runway_guided_closeup.png",
}


def rounded_box(ax, x, y, w, h, text, edge, fill, *, bold=False):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0,rounding_size=1.5",
        linewidth=0.65, edgecolor=edge, facecolor=fill, zorder=3,
    )
    ax.add_patch(patch)
    text_artist = ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=6.8,
        color=COLORS["neutral_dark"],
        weight="bold" if bold else "normal", linespacing=1.12, zorder=4,
    )
    ax._text_boxes.append((text_artist, patch))


def arrow(ax, start, end, color=COLORS["neutral_dark"]):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=5.5,
        linewidth=0.65, color=color, shrinkA=0.5, shrinkB=0.5, zorder=5,
    ))


def trajectory_panel(fig, rect, image, title, color, *, trim_bottom=0):
    # Physical point coordinates (left, top, width, height). Images retain
    # their original aspect ratio; only their placement and size change.
    page_w, page_h = fig.get_size_inches() * 72
    x, y, w, h = rect
    panel = fig.add_axes((x/page_w, 1-(y+h)/page_h, w/page_w, h/page_h))
    panel.imshow(image)
    if trim_bottom:
        # Exclude an inherited screenshot border from the display viewport.
        # The supplied source asset itself remains unchanged.
        panel.set_ylim(image.shape[0]-trim_bottom-0.5, -0.5)
    panel.set_xticks([])
    panel.set_yticks([])
    for spine in panel.spines.values():
        spine.set_visible(False)
    fig.text((x+w/2)/page_w, 1-(y-5)/page_h, title,
             fontsize=6.6, ha="center", va="center",
             color=COLORS["neutral_dark"])


def load_images():
    return {
        name: np.asarray(Image.open(path).convert("RGB"))
        for name, path in ASSETS.items()
    }


def build(out: Path):
    global OUT
    OUT = out
    use_style()
    images = load_images()

    # 22% narrower and 38% shorter than the previous 7.14 x 3.25 in page.
    # Coordinates and labels are authored at the intended final print size.
    width_in = 0.78 * figsize("double")[0]
    height_pt = 145.0
    plt.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=(width_in, height_pt/72), layout="none")
    fig.set_layout_engine("none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, width_in*72)
    ax.set_ylim(height_pt, 0)
    ax.axis("off")
    ax._text_boxes = []

    ax.text(77, 8, "Training", ha="center", va="center",
            fontsize=7.2, weight="bold", color=COLORS["neutral_dark"])
    trajectory_panel(fig, (5, 30, 53, 38),
                     images["input_eham"], "EHAM recorded",
                     COLORS["recorded"])
    trajectory_panel(fig, (5, 87, 53, 38),
                     images["input_lszh"], "LSZH recorded",
                     COLORS["recorded"])
    rounded_box(
        ax, 79, 67, 70, 26,
        "Unconditional\nDDPMs: one per TMA",
        COLORS["unconditional"], lighten(COLORS["unconditional"], 0.94),
        bold=True,
    )
    ax.plot([59, 66, 66, 59], [49, 49, 106, 106],
            color=COLORS["recorded"], lw=0.6)
    arrow(ax, (66, 80), (78, 80), COLORS["unconditional"])
    ax.text(114, 60, "train once", ha="center", va="center",
            fontsize=6.1, color=COLORS["neutral_dark"])

    ax.text(252, 8, r"Inference: sample $p(x\mid c)$",
            ha="center", va="center", fontsize=7.2, weight="bold",
            color=COLORS["neutral_dark"])
    branch_x = 163
    ax.plot([150, branch_x], [80, 80],
            color=COLORS["neutral_dark"], lw=0.65)
    ax.plot([branch_x, branch_x], [37, 123],
            color=COLORS["neutral_dark"], lw=0.65)

    rows = [
        (37, COLORS["unconditional"], "No guidance\n" + r"$c=\varnothing$"),
        (80, COLORS["guided"], "Classifier guidance\n" + r"$c=\mathrm{holding}$"),
        (123, COLORS["target"], "Passage guidance\n" + r"$c=\mathrm{runway\ 18C}$"),
    ]

    for y, color, condition in rows:
        arrow(ax, (branch_x, y), (176, y), color)
        rounded_box(
            ax, 177, y-11, 78, 22, condition,
            color, lighten(color, 0.96),
        )
        arrow(ax, (256, y), (306 if y == 80 else 276, y), color)

    trajectory_panel(fig, (278, 21, 48, 32),
                     images["unconditional_eham"], "EHAM",
                     COLORS["unconditional"], trim_bottom=3)
    trajectory_panel(fig, (341, 21, 48, 32),
                     images["unconditional_lszh"], "LSZH",
                     COLORS["unconditional"])
    trajectory_panel(fig, (309.5, 64, 48, 32),
                     images["holding"], "Holding-rich",
                     COLORS["guided"])
    trajectory_panel(fig, (278, 107, 48, 32),
                     images["runway_overview"], "Runway 18C",
                     COLORS["target"])
    trajectory_panel(fig, (341, 107, 48, 32),
                     images["runway_closeup"], "Approach detail",
                     COLORS["target"])

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for txt, patch in ax._text_boxes:
        tb, pb = txt.get_window_extent(renderer), patch.get_window_extent(renderer)
        if tb.x0 < pb.x0+1 or tb.x1 > pb.x1-1 or tb.y0 < pb.y0 or tb.y1 > pb.y1:
            warnings.warn(f"Text exceeds its box: {txt.get_text()}", stacklevel=2)
    for text in list(ax.texts) + list(fig.texts):
        bbox = text.get_window_extent(renderer)
        if not fig.bbox.contains(bbox.x0, bbox.y0) or not fig.bbox.contains(bbox.x1, bbox.y1):
            warnings.warn(f"Text exceeds the figure: {text.get_text()}", stacklevel=2)

    outputs = []
    for fmt in ("pdf", "png"):
        # Saving through a different backend can restore the global layout
        # default, so disable it again before each format.
        fig.set_layout_engine("none")
        outputs.extend(save(fig, OUT / "methodology_overview", formats=(fmt,)))
    plt.close(fig)

    manifest = {
        "purpose": "paper overview of training and the three inference paths",
        "sources": {name: str(path.relative_to(Path(__file__).resolve().parent.parent)) for name, path in ASSETS.items()},
        "paper_caption": (
            "Generation paths used in this study. One unconditional DDPM per TMA is "
            "trained on recorded traffic. During inference, no condition gives "
            "ordinary samples, a holding classifier produces holding-rich Zurich "
            "traffic, and the differentiable passage loss guides Amsterdam "
            "trajectories towards runway 18C."
        ),
        "layout": {
            "input_arrangement": "vertically stacked",
            "width_fraction_of_textwidth": 0.78,
            "width_inches": width_in,
            "height_inches": height_pt/72,
            "previous_width_inches": figsize("double")[0],
            "previous_height_inches": 3.25,
            "includegraphics": r"\includegraphics[width=0.78\textwidth]{methodology_overview.pdf}",
            "source_images_unchanged": True,
            "display_trimming": {
                "unconditional_eham": {
                    "bottom_pixels": 3,
                    "reason": "remove the grey screenshot border",
                },
            },
        },
        "outputs": [str(path) for path in outputs],
    }
    (OUT / "methodology_overview.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
