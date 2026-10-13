#!/usr/bin/env python3
"""Compact paper rendering of the reviewed conditioned-kinematics analysis."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from model.motion import KIN, kinematics_1hz, resample_1hz
from model.data import as_the_model_sees_it
from model.plotting import kde_curve
from paper.style import COLORS, figsize, lighten, save, use_style

REF_LO, REF_HI = 0.1, 99.9
MAIN_LO, MAIN_HI = 0.05, 99.95
LSZH_SCALES = [0, 0.3, 1, 4, 32]
EHAM_SCALES = [0, 100, 300, 800]


def population_window(populations, key) -> tuple[float, float]:
    """Union of every population's central interval, so no curve is cut off."""
    lo = min(float(np.percentile(kin[key], MAIN_LO)) for _, kin, _, _ in populations)
    hi = max(float(np.percentile(kin[key], MAIN_HI)) for _, kin, _, _ in populations)
    pad = 0.04 * (hi - lo)
    return lo - pad, hi + pad


def draw(ax, populations, key, window, ref, use_log, show_all_tails=False):
    """Draw every population on one window.

    ``show_all_tails`` lowers the logarithmic floor to the smallest positive
    density actually drawn, so the isolated extreme values in the complete
    support panel are visible rather than sitting below the axis. Without it a
    panel can span the full support and still show none of it.
    """
    grid = np.linspace(window[0], window[1], 512)
    peaks, floors = [], []
    for name, kin, colour, style in populations:
        _g, dens = kde_curve(kin[key], grid=grid)
        if style == "-":
            ax.fill_between(_g, 0, dens, color=lighten(colour, 0.90), lw=0, zorder=2)
        ax.plot(_g, dens, color=colour, lw=1.3 if style == "-" else 1.0,
                linestyle=style, label=name, zorder=3)
        peaks.append(float(np.nanmax(dens)))
        # The density one single sample contributes at its own centre, under
        # Scott's rule. Anything an order of magnitude below this is the
        # smoothing tail of that one sample, not evidence of mass, so it sets
        # the floor: the panel then shows every real extreme and no numerical
        # noise below them.
        v = np.asarray(kin[key], np.float64)
        v = v[np.isfinite(v)]
        sigma = float(np.std(v, ddof=1)) * v.size ** (-1.0 / 5.0)
        if sigma > 0:
            floors.append(1.0 / (v.size * sigma * np.sqrt(2.0 * np.pi)))
    ax.axvspan(ref[0], ref[1], color=lighten(COLORS["recorded"], 0.88), zorder=0)
    for edge in ref:
        if window[0] <= edge <= window[1]:
            ax.axvline(edge, color=COLORS["recorded"], lw=0.7,
                       linestyle=(0, (1, 2)), zorder=1)
    ax.set_xlim(*window)
    if use_log:
        ax.set_yscale("log")
        if show_all_tails and floors:
            lo = max(1e-14, min(floors) * 0.2)
        else:
            lo = max(1e-12, min(p for p in peaks if p > 0) * 1e-3)
        ax.set_ylim(lo, max(peaks) * 6)
    else:
        ax.set_ylim(0.0, max(peaks) * 1.45)
    ax.grid(lw=0.3, alpha=0.45)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=5.8)


def populations(airport: str, data: dict, samples: dict):
    # The submitted script round-tripped validation through the scaler, but
    # read test positions directly. Preserve that convention for this figure.
    rec_val = kinematics_1hz(resample_1hz(as_the_model_sees_it(data["parts"]["val"], data["scaler"])))
    rec_test = kinematics_1hz(resample_1hz(data["parts"]["test"]))
    scales = LSZH_SCALES if airport == "lszh" else EHAM_SCALES
    palette = "guided" if airport == "lszh" else "target"
    shades = [COLORS["unconditional"]] + [
        lighten(COLORS[palette], f) for f in (0.55, 0.35, 0.15, 0.0)
    ]
    pops = [
        ("recorded validation", rec_val,
         lighten(COLORS["recorded"], 0.45), (0, (3, 2))),
        ("recorded test", rec_test, COLORS["recorded"], "-"),
    ]
    for i, scale in enumerate(scales):
        kin = kinematics_1hz(resample_1hz(samples[scale]))
        name = "unconditional" if scale == 0 else f"scale {scale:g}"
        pops.append((name, kin, shades[i], "-"))
    return pops


def build(out: Path, data: dict, samples: dict, reference: bool = True) -> None:
    OUT = out / "conditioned_kinematics_paper"
    use_style()
    fig, axes = plt.subplots(2, 4, figsize=figsize("double", height_in=3.15))
    airports = (("lszh", "Zurich"), ("eham", "Amsterdam"))

    for row, (airport, row_label) in enumerate(airports):
        pops = populations(airport, data[airport], samples[airport])
        rec = pops[0][1]
        for col, (key, label, _fmt) in enumerate(KIN):
            ref = (float(np.percentile(rec[key], REF_LO)),
                   float(np.percentile(rec[key], REF_HI)))
            draw(axes[row, col], pops, key, population_window(pops, key),
                 ref, use_log=True)
            axes[row, col].set_xlabel(label, fontsize=6.2, labelpad=1.5)
            axes[row, col].tick_params(labelsize=5.4, pad=1.2)
            if col == 0:
                axes[row, col].set_ylabel(
                    f"{row_label}\ndensity (log)", fontsize=6.2, labelpad=2.0)
            else:
                axes[row, col].set_ylabel("")

    orange = [lighten(COLORS["guided"], f) for f in (0.55, 0.35, 0.15, 0.0)]
    green = [lighten(COLORS["target"], f) for f in (0.55, 0.35, 0.15)]
    colours = [lighten(COLORS["recorded"], 0.45), COLORS["recorded"],
               COLORS["unconditional"], *orange, *green]
    labels = ["recorded validation", "recorded test", "unconditional",
              "$s_h=0.3$", "$s_h=1$", "$s_h=4$", "$s_h=32$",
              "$s_g=100$", "$s_g=300$", "$s_g=800$"]
    styles = [(0, (3, 2)), "-", "-", "-", "-", "-", "-", "-", "-", "-"]
    handles = [Line2D([0], [0], color=c, lw=1.25, linestyle=s)
               for c, s in zip(colours, styles)]

    bottom, top = 0.105, 0.015
    fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, 1.0 - bottom - top),
                                h_pad=0.025, w_pad=0.025)
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               fontsize=5.6, columnspacing=1.1, handlelength=2.0,
               bbox_to_anchor=(0.5, 0.008))
    if not reference:
        fig.suptitle("New sample set", fontsize=7)
    paths = save(fig, OUT)
    plt.close(fig)
    for path in paths:
        print(path)
