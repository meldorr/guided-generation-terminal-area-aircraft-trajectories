#!/usr/bin/env python3
"""Build the paper version of the approved unconditional occupancy figure.

The numerical analysis is frozen at ``unconditional-occupancy-approved``.
This script only changes presentation: it adds map furniture and keeps the
colour explanation in the LaTeX caption rather than beneath the figure.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from model.metrics import MetricSpace, occupancy, total_variation
from paper.maps import north_arrow, scale_bar, tracks
from paper.style import COLORS, figsize, save, use_style

CLIP_PERCENTILE = 99.5
LINE = {"eham": {"lw": 0.10, "alpha": 0.055},
        "lszh": {"lw": 0.13, "alpha": 0.10}}
NAME = {"eham": "EHAM", "lszh": "LSZH"}


def build(out: Path, populations: dict, cfg: dict, reference: bool = True) -> None:
    OUT = out
    use_style()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = {}
    for airport in ("eham", "lszh"):
        data = populations[airport]
        space = (MetricSpace.from_frozen_edges(data["metric_space"]) if reference else
                 MetricSpace(data["train"]))
        fields = {
            key: occupancy(data[key], space)
            for key in ("validation", "test", "generated")
        }
        rows[airport] = {
            "data": data,
            "extent": (
                space.x_edges[0] / 1000.0,
                space.x_edges[-1] / 1000.0,
                space.y_edges[0] / 1000.0,
                space.y_edges[-1] / 1000.0,
            ),
            "diff_vt": 100.0 * (fields["validation"] - fields["test"]),
            "diff_gt": 100.0 * (fields["generated"] - fields["test"]),
            "tv_vt": total_variation(fields["validation"], fields["test"]),
            "tv_gt": total_variation(fields["generated"], fields["test"]),
        }

    pooled = np.concatenate(
        [np.abs(row[key]).ravel() for row in rows.values()
         for key in ("diff_vt", "diff_gt")]
    )
    vmax = float(np.percentile(pooled, CLIP_PERCENTILE))

    fig, axes = plt.subplots(2, 4, figsize=figsize("double", height_in=4.0))
    image = None
    for row_index, airport in enumerate(("eham", "lszh")):
        row = rows[airport]
        x0, x1, y0, y1 = row["extent"]

        for column, (key, colour) in enumerate((
            ("test", COLORS["recorded"]),
            ("generated", COLORS["unconditional"]),
        )):
            ax = axes[row_index, column]
            trajectories = row["data"][key]
            tracks(
                ax,
                [trajectory[:, :2] / 1000.0 for trajectory in trajectories],
                colour,
                lw=LINE[airport]["lw"],
                alpha=LINE[airport]["alpha"],
                zorder=2,
                rasterize_over=0,
            )
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)

        scale_bar(axes[row_index, 0], 25.0, "25 km", x=0.06, y=0.055,
                  fontsize=5.4, lw=1.4)
        north_arrow(axes[row_index, 0], x=0.91, y=0.80, size=0.085,
                    fontsize=5.6)

        for column, (key, label, value) in enumerate((
            ("diff_vt", r"TV$(V,T)$", row["tv_vt"]),
            ("diff_gt", r"TV$(G,T)$", row["tv_gt"]),
        ), start=2):
            ax = axes[row_index, column]
            image = ax.imshow(
                row[key].T,
                origin="lower",
                extent=(x0, x1, y0, y1),
                cmap="RdBu_r",
                norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax),
                interpolation="nearest",
                rasterized=True,
            )
            ax.text(
                0.97,
                0.04,
                f"{label} {value:.3f}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=5.8,
                color=COLORS["neutral_dark"],
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="none",
                          alpha=0.85),
            )

        for ax in axes[row_index]:
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_color(COLORS["neutral_light"])
        axes[row_index, 0].set_ylabel(
            NAME[airport], fontsize=8.2, color=COLORS["neutral_dark"], labelpad=4
        )

    for column, title in enumerate((
        "recorded test",
        "unconditional generated",
        r"validation $-$ test",
        r"generated $-$ test",
    )):
        axes[0, column].set_title(title, fontsize=6.7, pad=3.0)

    bottom = 0.120
    fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, 1.0 - bottom))
    colourbar_axis = fig.add_axes([0.35, 0.042, 0.30, 0.020])
    colourbar = fig.colorbar(image, cax=colourbar_axis, orientation="horizontal")
    colourbar.set_label("normalised occupancy difference (% points per cell)",
                        fontsize=5.7, labelpad=2.5)
    colourbar.ax.xaxis.set_label_position("top")
    colourbar.ax.tick_params(labelsize=5.5, length=2.0, pad=1.4)
    colourbar.outline.set_visible(False)

    outputs = save(fig, OUT / "unconditional_occupancy_paper")
    plt.close(fig)
    for output in outputs:
        print(output)
