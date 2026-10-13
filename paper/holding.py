#!/usr/bin/env python3
"""Paper Figure 2 using the independent clean holding evaluator.

The recorded panel uses the manually corrected validation labels. Generated
panels use the clean evaluator trained separately from the noisy classifier
that supplies the guidance gradient. Frozen Stage 3 samples are read unchanged.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import matplotlib.pyplot as plt
from paper.maps import equal_square, north_arrow, scale_bar, tracks
from paper.style import COLORS, figsize, lighten, save, use_style
from model.seeding import substream

PAPER_SCALES = (0.0, 0.3, 32.0)
HALF_KM = 90.0
N_DRAWN = 150


def condition_colour(scale: float | None) -> str:
    if scale is None:
        return COLORS["recorded"]
    return COLORS["unconditional"] if scale == 0.0 else COLORS["guided"]


def panel(ax, traj: np.ndarray, holding: np.ndarray, colour: str, title: str,
          first: bool) -> None:
    faint = [np.column_stack((t[:, 0], t[:, 1])) / 1000.0
             for t in traj[~holding]]
    strong = [np.column_stack((t[:, 0], t[:, 1])) / 1000.0
              for t in traj[holding]]
    if faint:
        tracks(ax, faint, lighten(colour, 0.72), lw=0.22, alpha=0.85, zorder=2)
    if strong:
        tracks(ax, strong, colour, lw=0.5, alpha=0.9, zorder=3)
    equal_square(ax, 0.0, 0.0, HALF_KM)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
        spine.set_color(COLORS["neutral_light"])
    ax.set_title(title, fontsize=6.4, color=COLORS["neutral_dark"], pad=2.5)
    if first:
        scale_bar(ax, 25.0, "25 km", x=0.05, y=0.05, fontsize=5.6, lw=1.4)
        north_arrow(ax, x=0.90, y=0.78, size=0.11, fontsize=5.8)


def build(out: Path, samples, probabilities, threshold: float, data: dict, seed: int = 42) -> None:
    OUT = out
    use_style()
    rates = {s: float((probabilities[f"scale_{s:g}"] >= threshold).mean()) for s in PAPER_SCALES}
    n_total = len(samples["scale_0"])
    rng = substream(seed, "sweep_panels/subset")
    subset = np.sort(rng.choice(n_total, size=min(N_DRAWN, n_total), replace=False))

    val = data["parts"]["val"]
    val_holding = data["holding"]["val"]
    val_rate = float(val_holding.mean())
    rec_rng = substream(seed, "sweep_panels/recorded")
    rec_rows = np.sort(rec_rng.choice(len(val), size=min(N_DRAWN, len(val)), replace=False))

    entries = [(val[rec_rows], val_holding[rec_rows], condition_colour(None),
                f"recorded validation\n{val_rate * 100:.2f}% curated holdings")]
    subset_rates = {}
    for scale in PAPER_SCALES:
        key = f"scale_{scale:g}"
        traj = np.asarray(samples[key][subset], np.float64)
        hold = np.asarray(probabilities[key])[subset] >= threshold
        subset_rates[key] = float(hold.mean())
        label = "unguided" if scale == 0 else rf"$s_h={scale:g}$"
        entries.append((traj, hold, condition_colour(scale),
                        f"{label}\n{rates[scale] * 100:.2f}% holdings"))

    fig, axes = plt.subplots(1, 4, figsize=figsize("double", height_in=1.82))
    for i, (ax, entry) in enumerate(zip(axes, entries)):
        panel(ax, *entry, first=(i == 0))
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 1.0))
    outputs = save(fig, OUT / "holding_sweep_classifier_lszh")
    plt.close(fig)

    manifest = {
        "purpose": "paper Figure 2 with clean-classifier evaluation",
        "seed": seed,
        "generated_evaluator": "independent clean TCN classifier",
        "evaluator_threshold": threshold,
        "evaluator_used_for_guidance": False,
        "recorded_reference": "manually corrected curated validation labels",
        "generated_condition_rates": {f"{s:g}": rates[s] for s in PAPER_SCALES},
        "matched_generated_rows": [int(i) for i in subset],
        "generated_subset_rates": subset_rates,
        "recorded_rows": [int(i) for i in rec_rows],
        "recorded_curated_rate": val_rate,
        "n_drawn_per_panel": int(len(subset)),
        "n_generated_per_condition": n_total,
        "limits_km": [-HALF_KM, HALF_KM],
        "grid": False,
        "outputs": [str(p) for p in outputs],
    }
    (OUT / "holding_sweep_classifier_lszh.json").write_text(
        json.dumps(manifest, indent=2) + "\n")
