#!/usr/bin/env python3
"""Column-width TCN U-Net, stage, and residual-block architecture diagram.

Coordinates are PDF points, so type sizes are set at final print size.
Architecture follows model/tcn.py; the trained model uses dropout=0.
"""
from __future__ import annotations
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, FancyArrowPatch
from paper.style import COLORS, figsize, lighten, save, use_style

INK, MUTED = COLORS["neutral_dark"], COLORS["recorded"]
BLUE, TEAL = COLORS["unconditional"], COLORS["target"]
PALE, TIME_FILL = lighten(BLUE, 0.95), lighten(TEAL, 0.95)
HEIGHT = 291.0


def label(ax, x, y, text, size=7.2, ha="center", color=INK,
          weight="normal", background=False):
    return ax.text(
        x, y, text, fontsize=size, color=color, ha=ha, va="center",
        fontweight=weight, linespacing=1.15, zorder=5,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.7)
        if background else None,
    )


def card(ax, x, y, w, h, text=None, size=7.2, face=PALE, edge=BLUE):
    shape = FancyBboxPatch(
        (x-w/2, y-h/2), w, h,
        boxstyle="round,pad=0,rounding_size=1.5",
        linewidth=0.6, edgecolor=edge, facecolor=face, zorder=3,
    )
    ax.add_patch(shape)
    if text:
        txt = label(ax, x, y, text, size)
        ax._diagram_text_boxes.append((txt, shape))
    return shape


def arrow(ax, start, end, color=INK, dashed=False, lw=0.65):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=5.5,
        linewidth=lw, color=color, shrinkA=0.6, shrinkB=0.6,
        linestyle=(0, (3, 2)) if dashed else "-", zorder=2,
    ))


def line(ax, points, color=INK, dashed=False, lw=0.65):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, lw=lw, zorder=4,
            linestyle=(0, (3, 2)) if dashed else "-",
            solid_capstyle="round", solid_joinstyle="round")


def add_node(ax, x, y):
    ax.add_patch(Circle((x, y), 4.7, facecolor="white", edgecolor=INK,
                        linewidth=0.65, zorder=3))
    label(ax, x, y-0.2, "+", 9.0)


def panel_heading(ax, y, letter, title, detail=None):
    label(ax, 7, y, f"({letter})  {title}", 8.0, ha="left", weight="bold")
    if detail:
        label(ax, 244, y, detail, 6.4, ha="right", color=MUTED)


def build(out: Path) -> None:
    OUT = out / "tcn_unet_architecture"
    use_style()
    width = figsize("single")[0]
    fig = plt.figure(figsize=(width, HEIGHT/72), layout="none")
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width*72), ylim=(HEIGHT, 0))
    ax.axis("off")
    ax._diagram_text_boxes = []

    # (a) Four encoder levels, three downsamplings, a middle stage, and three
    # decoder levels with three upsamplings. Each small card is one TCN stage.
    panel_heading(ax, 9, "a", "TCN U-Net", r"channels $\times$ samples")
    left, right = 45, 206
    label(ax, left, 27, r"$x_t\;(4\times200)$", 8.0)
    label(ax, right, 27, r"$\epsilon_\theta(x_t,t)\;(4\times200)$", 8.0)
    arrow(ax, (left, 33), (left, 51))
    label(ax, left-4, 42, "Conv", 6.2, ha="right", background=True)
    arrow(ax, (right, 51), (right, 33))
    label(ax, 215, 42, "GN, SiLU\nConv", 5.9, ha="left")

    card(ax, 125.5, 30, 67, 23,
         "step $t$\nsinusoidal + MLP", size=6.7, face=TIME_FILL, edge=TEAL)
    arrow(ax, (92, 35), (66, 51), color=TEAL, dashed=True, lw=0.6)
    arrow(ax, (159, 35), (185, 51), color=TEAL, dashed=True, lw=0.6)
    label(ax, 125.5, 48, "256-d embedding to all blocks", 6.1,
          color=MUTED, background=True)

    enc_dims = ((64, 200), (128, 100), (256, 50), (512, 25))
    rows = (60, 85, 110, 135)
    for i, ((channels, length), y) in enumerate(zip(enc_dims, rows)):
        card(ax, left, y, 72, 17,
             rf"E{i}   $ {channels}\times{length}$", 7.4)
        if i < 3:
            card(ax, right, y, 72, 17,
                 rf"D{i}   $ {channels}\times{length}$", 7.4)
            arrow(ax, (82, y), (169, y), color=MUTED, dashed=True, lw=0.6)
            arrow(ax, (left, y+9), (left, rows[i+1]-9))
            label(ax, 60, y+12.5, r"$\div 2$", 6.5)
        if i < 2:
            arrow(ax, (right, rows[i+1]-9), (right, y+9))
            label(ax, 222, y+12.5, r"$\times 2$", 6.5)

    label(ax, 125.5, 71, "skip concatenation", 6.4,
          color=MUTED, background=True)
    card(ax, 141, 135, 72, 17, r"Middle   $512\times25$", 7.0)
    arrow(ax, (82, 135), (104, 135))
    line(ax, [(178, 135), (right, 135), (right, 128)])
    arrow(ax, (right, 128), (right, 119))
    label(ax, 222, 125, r"$\times 2$", 6.5)

    # (b) The same three-block sequence is used in every stage.
    line(ax, [(7, 153), (244, 153)], color=COLORS["neutral_light"], lw=0.45)
    panel_heading(ax, 164, "b", r"Each stage: TCN $\times3$", "length preserved")
    block_xs = (44, 125.5, 207)
    for x, d in zip(block_xs, (1, 2, 4)):
        card(ax, x, 185, 65, 25, f"Residual block\ndilation $d={d}$", 7.1)
    arrow(ax, (77.5, 185), (92, 185))
    arrow(ax, (159, 185), (173.5, 185))

    # (c) Explicit time and residual addition nodes avoid repeated prose.
    line(ax, [(7, 207), (244, 207)], color=COLORS["neutral_light"], lw=0.45)
    panel_heading(ax, 218, "c", "Inside one residual block", "kernel size 3")
    y = 259
    label(ax, 7, y, "$h$", 8.5)
    arrow(ax, (12, y), (26, y))
    ax.add_patch(Circle((20, y), 1.1, color=INK, zorder=3))
    for x in (54, 149):
        card(ax, x, y, 55, 33)
        label(ax, x, y-10.5, "Conv1D ($d$)", 7.0)
        label(ax, x, y, "GroupNorm", 7.0)
        label(ax, x, y+10.5, "SiLU", 7.0)
        for dy in (-5.5, 5.5):
            line(ax, [(x-27, y+dy), (x+27, y+dy)],
                 color=lighten(BLUE, 0.7), lw=0.4)
    add_node(ax, 101, y)
    arrow(ax, (82, y), (96, y))
    arrow(ax, (106, y), (121, y))
    add_node(ax, 207, y)
    arrow(ax, (177, y), (202, y))
    arrow(ax, (212, y), (238, y))
    label(ax, 244, y, "$h'$", 8.5)

    label(ax, 43, 233, "$e_t$", 8.0)
    arrow(ax, (49, 233), (68, 233), color=TEAL)
    card(ax, 101, 233, 64, 13, r"SiLU $\rightarrow$ Linear", 6.7,
         face=TIME_FILL, edge=TEAL)
    arrow(ax, (101, 240), (101, y-5), color=TEAL)
    line(ax, [(20, y), (20, 284), (207, 284), (207, 278)])
    arrow(ax, (207, 278), (207, y+5))
    label(ax, 123, 284, r"identity or $1\times1$ Conv", 6.6, background=True)

    # Geometry checks catch clipped labels and undersized cards.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for txt, shape in ax._diagram_text_boxes:
        tb, bb = txt.get_window_extent(renderer), shape.get_window_extent(renderer)
        if tb.x0 < bb.x0+1 or tb.x1 > bb.x1-1 or tb.y0 < bb.y0 or tb.y1 > bb.y1:
            warnings.warn(f"Text exceeds its card: {txt.get_text()}", stacklevel=2)
    for txt in ax.texts:
        bb = txt.get_window_extent(renderer)
        if not fig.bbox.contains(bb.x0, bb.y0) or not fig.bbox.contains(bb.x1, bb.y1):
            warnings.warn(f"Text exceeds the canvas: {txt.get_text()}", stacklevel=2)
    save(fig, OUT, formats=("pdf", "png", "svg"))
    plt.close(fig)
