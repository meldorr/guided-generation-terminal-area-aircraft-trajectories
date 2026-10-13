"""Original map annotations for the manuscript figures."""
from __future__ import annotations
import numpy as np
from .style import COLORS

def north_arrow(ax, x=0.93, y=0.90, size=0.075, color=None, fontsize=6.5):
    """A north indicator in axes coordinates.

    All maps here are north-up projected frames, so the arrow is a reading aid
    rather than a rotation: it tells the reader the axes are geographic.
    """
    c = color or COLORS["neutral_dark"]
    ax.annotate("", xy=(x, y + size), xytext=(x, y),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=c,
                                mutation_scale=7))
    ax.text(x, y + size + 0.012, "N", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=fontsize, color=c, fontweight="bold")


def scale_bar(ax, length, label=None, x=0.06, y=0.06, color=None,
              fontsize=6.5, lw=1.8):
    """A scale bar ``length`` data units long, placed in axes coordinates.

    Drawn in data coordinates so it stays truthful when the axes are equal
    aspect, but positioned in axes fractions so it lands where it is wanted.
    """
    c = color or COLORS["neutral_dark"]
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xs = x0 + x * (x1 - x0)
    ys = y0 + y * (y1 - y0)
    ax.plot([xs, xs + length], [ys, ys], color=c, lw=lw,
            solid_capstyle="butt", zorder=8)
    for xt in (xs, xs + length):
        ax.plot([xt, xt], [ys - 0.008 * (y1 - y0), ys + 0.008 * (y1 - y0)],
                color=c, lw=lw * 0.55, zorder=8)
    ax.text(xs + length / 2, ys + 0.018 * (y1 - y0), label or f"{length:g}",
            ha="center", va="bottom", fontsize=fontsize, color=c, zorder=8)


def occupancy(ax, x, y, gridsize=170, cmap="Greys", vmin_count=1, **kw):
    """Log-count hexbin occupancy of every trajectory sample.

    The full population is represented by density; the deterministic subset is
    drawn on top as individual tracks. Rasterized, because a hexbin of millions
    of samples is an image in all but name and the vector version is enormous.
    """
    hb = ax.hexbin(x, y, gridsize=gridsize, bins="log", cmap=cmap,
                   mincnt=vmin_count, linewidths=0.0, zorder=1, **kw)
    hb.set_rasterized(True)
    return hb


def tracks(ax, xy, color, lw=0.35, alpha=0.75, zorder=3, label=None,
           rasterize_over=400, **kw):
    """Draw a set of trajectories as one collection.

    ``xy`` is a sequence of (T, 2) arrays. A collection is used rather than a
    loop of ``plot`` calls so the PDF holds one object instead of hundreds.
    """
    from matplotlib.collections import LineCollection

    lc = LineCollection(list(xy), colors=color, linewidths=lw, alpha=alpha,
                        zorder=zorder, label=label, **kw)
    if len(xy) > rasterize_over:
        lc.set_rasterized(True)
    ax.add_collection(lc)
    return lc


def equal_square(ax, cx, cy, half, grid: bool = False):
    """Centre an equal-aspect map on (cx, cy) with a fixed half-width.

    The grid is turned **off** by default. PLAN.md §6A: no Cartesian grid lines
    on any panel carrying trajectories, occupancy, entry points, endpoints,
    runways or other map geometry --- a rectangular lattice over a map competes
    with the geometry the reader is there to see, and implies a reference frame
    the data does not have. Quantitative non-spatial panels keep their light
    grid, where it helps values be read.
    """
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.grid(grid)
