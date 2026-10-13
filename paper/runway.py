#!/usr/bin/env python3
"""Paper-only Stage 4.1 runway close-ups with recorded test traffic as reference.

The frozen Stage 4.1 samples and figures are not modified. The generated
columns use the same 60 matched rows as the approved figure. The recorded
column shows a deterministic random sample of 60 trajectories from the complete
held-out EHAM test split, preserving the visible spread around all runways.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from model.runway_plotting import PAPER_ROWS
from model.seeding import substream
from model.tube import axes as runway_axes, START_M, END_M, HALF_WIDTH_M
from paper.style import COLORS, figsize, lighten, save, use_style

N_SHOWN = 60
ZOOM_HALF_KM = 9.0


def bare(ax):
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color(COLORS["neutral_light"])


def draw_geometry(ax, geometry, label_runways=False):
    thr = np.asarray(geometry["18C"]["threshold_xy_m"])
    u, v = runway_axes(geometry["18C"]["heading_deg"])
    p0, p1 = thr - START_M * u, thr - END_M * u
    for ident in sorted(geometry):
        rw = geometry[ident]
        t = np.asarray(rw["threshold_xy_m"])
        direction, _ = runway_axes(rw["heading_deg"])
        end = t + 3000 * direction
        ax.plot([t[0]/1000, end[0]/1000], [t[1]/1000, end[1]/1000],
                color=lighten(COLORS["neutral_dark"], 0.55), lw=1.1, zorder=4,
                solid_capstyle="butt", label="nearby runways" if ident == "04" else None)
        if label_runways:
            ax.annotate(ident, t/1000, fontsize=4.6,
                        color=lighten(COLORS["neutral_dark"], 0.35),
                        xytext=(2, 2), textcoords="offset points", zorder=9)
    corners = np.asarray([p0+HALF_WIDTH_M*v, p1+HALF_WIDTH_M*v,
                          p1-HALF_WIDTH_M*v, p0-HALF_WIDTH_M*v, p0+HALF_WIDTH_M*v])/1000
    ax.plot(corners[:, 0], corners[:, 1], color=COLORS["target"], lw=1.2,
            zorder=7, label="passage tube")
    ax.plot(*(thr/1000), marker="+", ms=7, mew=1.4,
            color=COLORS["neutral_dark"], linestyle="none", zorder=8, label="18C threshold")


def add_tracks(ax, trajectories: np.ndarray, colour: str) -> None:
    segments = [f[:, :2] / 1000.0 for f in trajectories]
    ax.add_collection(LineCollection(segments, colors=colour, linewidths=0.4,
                                     alpha=0.65, zorder=3))


def build(out: Path, samples: dict, recorded: np.ndarray, report: dict,
          geometry: dict, reference: bool = True, seed: int = 42) -> None:
    OUT = out
    use_style()
    n = min(N_SHOWN, *(len(x) for x in samples.values()))
    generated_rows = (np.asarray(PAPER_ROWS) if reference else
                      np.sort(substream(seed, "runway/figure/matched").choice(len(samples[0]), n, replace=False)))
    recorded_rows = np.sort(substream(seed, "paper_figures/stage41/test_subset").choice(
        len(recorded), min(N_SHOWN, len(recorded)), replace=False))
    samples = {s: x[generated_rows] for s, x in samples.items()}
    conditions = {row["scale"]: row for row in report["conditions"]}
    ref = report["recorded"]["test"]["all"]
    recorded_rates = {"passage": ref["ordered_passage"], "endpoint": ref["endpoint_compliance"]}
    columns = [("recorded test", recorded[recorded_rows], None)] + [
        (f"scale {scale:g}", samples[scale], scale) for scale in samples
    ]

    # Lay out the equal-aspect panels in physical points. Reserve space for
    # both title lines and the legend without changing the figure page size.
    plt.rcParams["figure.constrained_layout.use"] = False
    fig = plt.figure(figsize=figsize("double", height_in=1.85), layout="none")
    fig.set_layout_engine("none")
    width_pt, height_pt = fig.get_size_inches() * 72
    side_margin_pt, gap_pt, bottom_pt = 3.0, 4.0, 15.0
    panel_pt = (width_pt - 2*side_margin_pt - (len(columns)-1)*gap_pt) / len(columns)
    axes = [fig.add_axes([
        (side_margin_pt + col*(panel_pt+gap_pt))/width_pt,
        bottom_pt/height_pt, panel_pt/width_pt, panel_pt/height_pt,
    ]) for col in range(len(columns))]
    threshold = np.asarray(geometry["18C"]["threshold_xy_m"])
    for col, (name, trajectories, scale) in enumerate(columns):
        colour = COLORS["recorded"] if scale is None else COLORS["unconditional"]
        ax = axes[col]
        add_tracks(ax, trajectories, colour)
        draw_geometry(ax, geometry, label_runways=(col == 0))
        ax.set_xlim(threshold[0] / 1000 - ZOOM_HALF_KM,
                    threshold[0] / 1000 + ZOOM_HALF_KM)
        ax.set_ylim(threshold[1] / 1000 - ZOOM_HALF_KM,
                    threshold[1] / 1000 + ZOOM_HALF_KM)
        bare(ax)
        if scale is None:
            passage_rate = recorded_rates["passage"] * 100
            endpoint = recorded_rates["endpoint"] * 100
        else:
            passage_rate = conditions[scale]["ordered_passage"] * 100
            endpoint = conditions[scale]["endpoint_compliance"] * 100
        axes[col].set_title(
            f"{name}\npassage {passage_rate:.1f} %, endpoint {endpoint:.1f} %",
            fontsize=5.8, pad=3.0)

    handles, labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               fontsize=6.0, bbox_to_anchor=(0.5, 0.012))

    # Measure the complete two-line titles rather than assuming their height.
    # If required, shorten every square equally and retain the same map limits.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points_per_pixel = 72 / fig.dpi
    min_top_margin_pt = 3.0
    overflow_pt = max(
        (ax.title.get_window_extent(renderer).y1-fig.bbox.y1)*points_per_pixel
        + min_top_margin_pt for ax in axes)
    if overflow_pt > 0:
        reduced_panel_pt = panel_pt - overflow_pt
        for col, ax in enumerate(axes):
            ax.set_position([
                (side_margin_pt + col*(panel_pt+gap_pt) + overflow_pt/2)/width_pt,
                bottom_pt/height_pt,
                reduced_panel_pt/width_pt, reduced_panel_pt/height_pt,
            ])
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    for text in [ax.title for ax in axes] + [legend]:
        bounds = text.get_window_extent(renderer)
        if not fig.bbox.contains(bounds.x0, bounds.y0) or not fig.bbox.contains(bounds.x1, bounds.y1):
            warnings.warn("Figure title or legend exceeds the page", stacklevel=2)
    title_top_margin_pt = min(
        (fig.bbox.y1-ax.title.get_window_extent(renderer).y1)*points_per_pixel
        for ax in axes)
    written = save(fig, OUT / "stage41_panels_with_test_eham")
    plt.close(fig)

    record = {
        "purpose": "paper-only Stage 4.1 runway close-ups with complete recorded test reference",
        "view": "runway close-up only",
        "layout": {
            "width_pt": float(width_pt),
            "height_pt": float(height_pt),
            "title_top_margin_pt": float(title_top_margin_pt),
            "title_and_legend_bounds_checked": True,
        },
        "frozen_stage_modified": False,
        "recorded_population": "complete EHAM test split",
        "n_recorded_population": int(len(recorded)),
        "n_recorded_shown": int(len(recorded_rows)),
        "recorded_rows_within_test": recorded_rows.tolist(),
        "recorded_rates": recorded_rates,
        "n_generated_per_scale": int(report["conditions"][0]["n"]),
        "n_generated_shown": int(len(generated_rows)),
        "generated_rows": generated_rows.tolist(),
        "generated_scales": list(samples),
        "files": [str(path) for path in written],
    }
    (OUT / "stage41_panels_with_test_eham.json").write_text(
        json.dumps(record, indent=1) + "\n")
