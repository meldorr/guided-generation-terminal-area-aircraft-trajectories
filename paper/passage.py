"""Original passage geometry and overlapping-window illustration."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
VERMILION = "#D55E00"
GREY = "#777777"
BLACK = "#222222"

def build(out: Path):
    plt.rcdefaults()
    plt.switch_backend("Agg")
    # The original macOS canvas rounded 10.2 in to 1019 pixels at 100 dpi.
    # Use its actual width explicitly so Agg reproduces the submitted layout.
    fig = plt.figure(figsize=(10.19, 5.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 1, height_ratios=[2.0, 1.05])

    # Spatial geometry
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(-6.6, 0.75)
    ax.set_ylim(-1.05, 1.55)
    ax.set_aspect("equal")
    ax.axis("off")

    # Runway centreline and threshold
    ax.plot([-6.5, 0.62], [0, 0], color=GREY, lw=0.8, ls=(0, (5, 4)), zorder=0)
    ax.plot([0, 0], [-0.24, 0.24], color=BLACK, lw=3.0, zorder=4)
    ax.plot([0, 0.62], [0, 0], color=GREY, lw=7.0, solid_capstyle="butt", zorder=1)
    ax.text(0, -0.36, "18C threshold", ha="center", va="top", fontsize=9)

    # Corridor and gate regions
    ax.add_patch(Rectangle((-5.0, -0.05), 2.0, 0.10,
                           facecolor=GREEN, edgecolor=GREEN, alpha=0.18, lw=1.5,
                           zorder=1))
    ax.add_patch(Circle((-5.0, 0), 0.25, facecolor="none",
                        edgecolor=VERMILION, lw=1.4, ls=(0, (4, 3)), zorder=2))
    ax.add_patch(Circle((-3.0, 0), 0.25, facecolor="none",
                        edgecolor=VERMILION, lw=1.4, ls=(0, (4, 3)), zorder=2))

    ax.annotate("upstream gate $g_u$\n5 km before threshold, 250 m radius", xy=(-5.0, 0.25),
                xytext=(-5.75, 0.92), ha="center", va="bottom", fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=0.8, color=GREY))
    ax.annotate("downstream gate $g_d$\n3 km before threshold, 250 m radius", xy=(-3.0, 0.25),
                xytext=(-2.55, 0.92), ha="center", va="bottom", fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=0.8, color=GREY))
    ax.text(-4.0, 0.20, "passage corridor $\\mathcal{R}$", ha="center",
            va="bottom", fontsize=9, fontweight="bold")
    ax.text(-4.0, -0.20, "2 km long, 100 m wide", ha="center",
            va="top", fontsize=8, color=GREY)

    # Example traffic flows
    x = np.linspace(-6.25, 0.42, 30)
    y = -0.58 * np.exp(-((x + 5.35) / 1.08) ** 2) + 0.055 * np.sin((x + 6.2) * 2.7)
    ax.plot(x, y + 0.18, color="#B8BDC2", lw=0.8, alpha=0.55, zorder=0)
    ax.plot(x, y - 0.14, color="#B8BDC2", lw=0.8, alpha=0.55, zorder=0)
    ax.plot(x, y, color=BLACK, lw=1.8, zorder=3)
    ax.add_patch(FancyArrowPatch((x[-3], y[-3]), (x[-1], y[-1]),
                                 arrowstyle="-|>", mutation_scale=11,
                                 color=BLACK, lw=1.4, zorder=5))

    # Window membership colours on the example trajectory
    colors = [BLUE] * 6 + [PURPLE] * 18 + [ORANGE] * 6
    ax.scatter(x, y, c=colors, s=24, edgecolors="white", linewidths=0.5, zorder=4)

    # Three illustrative closest points to the corridor
    k3 = [12, 13, 14]
    ax.scatter(x[k3], y[k3], s=82, facecolors="none", edgecolors=BLACK,
               linewidths=1.5, zorder=6)
    ax.annotate("$K_3$: three closest points to $\\mathcal{R}$",
                xy=(x[13], y[13] + 0.06), xytext=(-4.05, 0.63),
                ha="center", va="bottom", fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=0.8, color=GREY))
    ax.text(-6.25, -0.78, "example trajectory and nearby flows", fontsize=8,
            color=GREY, ha="left")

    # Index windows
    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 31)
    ax2.set_ylim(-0.15, 3.1)
    ax2.axis("off")
    ax2.text(0.5, 2.84, "Final 30 trajectory points", fontsize=10,
             fontweight="bold", va="center")

    ax2.plot([1, 6], [2.28, 2.28], color=BLUE, lw=8, solid_capstyle="butt")
    ax2.plot([6, 24], [2.28, 2.28], color=PURPLE, lw=8, solid_capstyle="butt")
    ax2.plot([24, 30], [2.28, 2.28], color=ORANGE, lw=8, solid_capstyle="butt")
    ax2.text(3.5, 1.93, "first 6\nupstream only", ha="center", va="top",
             fontsize=8, color=BLUE)
    ax2.text(15, 1.93, "middle 18\neligible for both gates", ha="center",
             va="top", fontsize=8, color=PURPLE)
    ax2.text(27, 1.93, "last 6\ndownstream only", ha="center", va="top",
             fontsize=8, color=ORANGE)

    def bracket(x0, x1, y, color, label):
        ax2.plot([x0, x1], [y, y], color=color, lw=1.8)
        ax2.plot([x0, x0], [y - 0.10, y + 0.10], color=color, lw=1.8)
        ax2.plot([x1, x1], [y - 0.10, y + 0.10], color=color, lw=1.8)
        ax2.text((x0 + x1) / 2, y - 0.18, label, ha="center", va="top", fontsize=8)

    bracket(1, 24, 0.92, BLUE,
            "$W_u$: points 1–24 may satisfy the upstream gate")
    bracket(7, 30, 0.28, ORANGE,
            "$W_d$: points 7–30 may satisfy the downstream gate")

    fig.savefig(out / "runway-passage-diagram.png", dpi=300, bbox_inches="tight",
                facecolor="white")
    fig.savefig(out / "runway-passage-diagram.pdf", bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
