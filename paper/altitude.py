#!/usr/bin/env python3
"""Altitude distributions and vertical profiles of unconditional traffic.

Added for the revision. The paper's unconditional table reports altitude
JS/TV distances, and this figure shows the distributions behind those numbers.

Each airport row has two panels that share the altitude axis:

* The vertical profile is altitude against the time remaining to the final
  stored point. Aligning on the end puts the approach of every arrival at the
  same horizontal position, so common level-offs line up instead of being
  smeared by different entry times. A line is the median and a band is the
  10--90% range, drawn while each population keeps at least 10% of its flights.
* The altitude distribution is the histogram used for the table: every stored
  altitude sample, on the training-derived 80-bin ruler, for the same generated,
  validation and test populations. The printed JS distances are therefore the
  table entries, and ``scripts/make_paper_figures.py`` checks them against the
  evaluation report.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MultipleLocator

from model.metrics import (MetricSpace, T, Z, altitudes, js_distance,
                           total_variation)
from paper.style import COLORS, figsize, lighten, save, use_style

STEM = "unconditional_altitude_paper"
NAME = {"eham": "EHAM", "lszh": "LSZH"}
KEYS = ("generated", "validation", "test")
PAIRS = {"generated_vs_validation": ("generated", "validation"),
         "generated_vs_test": ("generated", "test"),
         "validation_vs_test": ("validation", "test")}

#: Profile resolution and summary. Time-to-go grid step in seconds.
PROFILE_STEP_S = 15.0
BAND = (10.0, 90.0)
#: The profile is drawn only while every population keeps this share of flights.
MIN_FRACTION = 0.10

STYLE = {
    "test": dict(color=COLORS["recorded"], ls="-", lw=1.1,
                 label="recorded test"),
    "validation": dict(color=lighten(COLORS["recorded"], 0.45), ls=(0, (3, 2)),
                       lw=0.9, label="recorded validation"),
    "generated": dict(color=COLORS["unconditional"], ls="-", lw=1.1,
                      label="unconditional generated"),
}


def metric_space(population: dict, cfg: dict, reference: bool) -> MetricSpace:
    """The ruler the unconditional evaluation used for this airport."""
    if reference:
        return MetricSpace.from_frozen_edges(population["metric_space"])
    ev = cfg["evaluation"]
    return MetricSpace(population["train"],
                       occupancy_bins=ev["occupancy_bins"],
                       hist_bins=ev["hist_bins"],
                       percentiles=tuple(ev["edge_percentiles"]),
                       pad_fraction=ev["edge_pad_fraction"])


def altitude_histograms(population: dict, cfg: dict, reference: bool):
    """The ruler and the table's normalised altitude histogram per population."""
    space = metric_space(population, cfg, reference)
    return space, {k: altitudes(population[k], space) for k in KEYS}


def altitude_distances(histograms: dict) -> dict:
    """JS distance and TV for the three reported comparisons."""
    return {label: {"js": js_distance(histograms[a], histograms[b]),
                    "tv": total_variation(histograms[a], histograms[b])}
            for label, (a, b) in PAIRS.items()}


def measure(populations: dict, cfg: dict, reference: bool = True) -> dict:
    """Altitude JS/TV per airport, exactly as the figure prints them."""
    return {airport: altitude_distances(
                altitude_histograms(populations[airport], cfg, reference)[1])
            for airport in NAME}


def time_to_go_altitudes(traj: np.ndarray, step_s: float = PROFILE_STEP_S):
    """Altitude of every flight on a common time-to-go grid.

    Returns ``(grid_s, values, dropped)``. ``values`` has one row per flight and
    NaN wherever the grid lies before that flight's first point. Flights whose
    elapsed time does not strictly increase cannot be interpolated and are
    dropped; ``dropped`` counts them so the record shows it. The paper's
    generated sets keep strictly increasing time throughout.
    """
    traj = np.asarray(traj, np.float64)
    time, alt = traj[:, :, T], traj[:, :, Z]
    valid = (np.diff(time, axis=1) > 0).all(axis=1)
    to_go = time[valid, -1:] - time[valid]          # decreasing along the track
    grid = np.arange(0.0, float(to_go[:, 0].max()) + step_s, step_s)
    values = np.full((int(valid.sum()), grid.size), np.nan)
    for i, (x, z) in enumerate(zip(to_go[:, ::-1], alt[valid][:, ::-1])):
        inside = grid <= x[-1]
        values[i, inside] = np.interp(grid[inside], x, z)
    return grid, values, int((~valid).sum())


def horizon(profiles: dict, min_fraction: float = MIN_FRACTION) -> int:
    """Number of grid points where every population keeps enough flights."""
    lengths = []
    for values in profiles.values():
        enough = np.isfinite(values).sum(axis=0) >= min_fraction * len(values)
        lengths.append(int(np.argmin(enough)) if not enough.all() else enough.size)
    return min(lengths)


def summarise(values: np.ndarray, n: int) -> dict:
    lo, median, hi = np.nanpercentile(values[:, :n], [BAND[0], 50.0, BAND[1]],
                                      axis=0)
    return {"lo": lo, "median": median, "hi": hi}


def draw_profile(ax, grid_min, summaries) -> None:
    # The two bands nearly coincide, so only the recorded one is filled; the
    # generated band is traced by its edges and both remain visible.
    test, gen = summaries["test"], summaries["generated"]
    ax.fill_between(grid_min, test["lo"], test["hi"],
                    color=lighten(COLORS["recorded"], 0.78), lw=0, zorder=1)
    for edge in ("lo", "hi"):
        ax.plot(grid_min, gen[edge], color=COLORS["unconditional"], lw=0.5,
                ls=(0, (2.5, 1.2)), zorder=3)
    for key in ("validation", "test", "generated"):
        s = STYLE[key]
        ax.plot(grid_min, summaries[key]["median"], color=s["color"],
                ls=s["ls"], lw=s["lw"], zorder=4)
    ax.set_xlim(grid_min[-1], 0.0)
    ax.xaxis.set_major_locator(MultipleLocator(5.0))


def draw_histogram(ax, edges, histograms, distances) -> None:
    ax.stairs(100.0 * histograms["test"], edges, orientation="horizontal",
              fill=True, color=lighten(COLORS["recorded"], 0.85), lw=0,
              zorder=1)
    for key in ("validation", "test", "generated"):
        s = STYLE[key]
        ax.stairs(100.0 * histograms[key], edges, orientation="horizontal",
                  color=s["color"], ls=s["ls"], lw=0.7,
                  zorder=3 if key == "generated" else 2)
    peak = max(100.0 * float(h.max()) for h in histograms.values())
    ax.set_xlim(0.0, peak * 1.08)
    gt = distances["generated_vs_test"]["js"]
    vt = distances["validation_vs_test"]["js"]
    ax.text(0.96, 0.97,
            f"JS$(G,T)$ {gt:.3f}\nJS$(V,T)$ {vt:.3f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.4,
            linespacing=1.25, color=COLORS["neutral_dark"],
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="none",
                      alpha=0.85), zorder=5)


def build(out: Path, populations: dict, cfg: dict,
          reference: bool = True) -> dict:
    """Draw the figure and return the altitude distances it printed."""
    use_style()
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        2, 2, figsize=figsize("single", height_in=3.35),
        gridspec_kw={"width_ratios": (1.65, 1.0)})
    record = {"figure": STEM, "mode": "paper reference" if reference else "new run",
              "profile": {"aligned_on": "final stored point of each flight",
                          "grid_step_s": PROFILE_STEP_S,
                          "band_percentiles": list(BAND),
                          "min_fraction_of_flights": MIN_FRACTION},
              "histogram": {"samples": "every stored altitude sample",
                            "edges": "training-derived altitude ruler of the "
                                     "unconditional evaluation"},
              "airports": {}}

    for row, airport in enumerate(("eham", "lszh")):
        data = populations[airport]
        space, histograms = altitude_histograms(data, cfg, reference)
        distances = altitude_distances(histograms)
        keys = KEYS

        grids, profiles, dropped = {}, {}, {}
        for k in keys:
            grids[k], profiles[k], dropped[k] = time_to_go_altitudes(data[k])
        n = horizon(profiles)
        grid_min = grids["test"][:n] / 60.0
        summaries = {k: summarise(profiles[k], n) for k in keys}

        prof_ax, hist_ax = axes[row]
        draw_profile(prof_ax, grid_min, summaries)
        draw_histogram(hist_ax, space.z_edges, histograms, distances)
        y0, y1 = float(space.z_edges[0]), float(space.z_edges[-1])
        for ax in (prof_ax, hist_ax):
            ax.set_ylim(y0, y1)
            ax.yaxis.set_major_locator(MultipleLocator(5000.0))
            ax.grid(lw=0.3, alpha=0.45)
            ax.tick_params(labelsize=5.6, pad=1.2)
        prof_ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _p: f"{v:,.0f}"))
        hist_ax.tick_params(labelleft=False)
        prof_ax.set_ylabel(f"{NAME[airport]}\naltitude (ft)", fontsize=6.4,
                           labelpad=2.0)

        record["airports"][airport] = {
            "flights": {k: int(len(data[k])) for k in keys},
            "flights_dropped_from_profile": dropped,
            "profile_horizon_min": float(grid_min[-1]),
            "z_edges_ft": [y0, y1],
            "hist_bins": int(len(space.z_edges) - 1),
            "altitude": distances,
            "profile_median_ft": {
                k: {f"{m:g}_min_to_go": float(np.interp(m, grid_min,
                                                         summaries[k]["median"]))
                    for m in (0, 2, 5, 10) if m <= grid_min[-1]}
                for k in keys},
        }

    axes[0, 0].set_title("vertical profile", fontsize=6.7, pad=3.0)
    axes[0, 1].set_title("altitude distribution", fontsize=6.7, pad=3.0)
    for ax in axes[1]:
        ax.set_xlabel("")
    axes[1, 0].set_xlabel("time to end of track (min)", fontsize=6.2,
                          labelpad=1.5)
    axes[1, 1].set_xlabel("altitude samples per bin (%)", fontsize=6.2,
                          labelpad=1.5)

    handles = [Line2D([0], [0], color=STYLE[k]["color"], ls=STYLE[k]["ls"],
                      lw=1.2) for k in ("test", "validation", "generated")]
    labels = [STYLE[k]["label"] for k in ("test", "validation", "generated")]
    bottom = 0.085
    fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, 1.0 - bottom),
                                h_pad=0.025, w_pad=0.025)
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=5.6, columnspacing=1.1, handlelength=2.0,
               bbox_to_anchor=(0.5, 0.004))
    if not reference:
        fig.suptitle("New sample set", fontsize=7)

    paths = save(fig, out / STEM)
    plt.close(fig)
    (out / f"{STEM}.json").write_text(json.dumps(record, indent=2) + "\n")
    for path in paths:
        print(path)
    return record
