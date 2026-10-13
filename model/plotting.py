"""Figure style, map furniture, and the unconditional occupancy figure.

One small module rather than a plotting package: the paper has few figures and
they share one style. Map panels carry no Cartesian grid -- a rectangular
lattice over an airspace map competes with the geometry the reader is there to
see and implies a reference frame the data does not have.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt                                     # noqa: E402
from matplotlib.collections import LineCollection                   # noqa: E402
from matplotlib.colors import TwoSlopeNorm                          # noqa: E402

COLORS = {
    "recorded": "#3c3c3c",
    "unconditional": "#1f6fb4",
    "neutral_dark": "#4d4d4d",
    "neutral_light": "#b4b4b4",
}

COLORS["recorded_test"] = "#3c3c3c"
COLORS["recorded_validation"] = "#8a8a8a"
COLORS["guided"] = "#d1660f"
COLORS["guided_strong"] = "#8c2d04"

NAME = {"eham": "EHAM", "lszh": "LSZH"}

#: Clip the shared colour scale here rather than at the extreme, so a handful
#: of cells cannot flatten all four difference maps to near-white.
CLIP_PERCENTILE = 99.5

#: Line weight and opacity for the unbinned panels, per airport: EHAM carries
#: 2.5 times the flights, so it needs the lighter setting to stay readable.
LINE = {"eham": {"lw": 0.10, "alpha": 0.055},
        "lszh": {"lw": 0.13, "alpha": 0.10}}

#: Paper column widths, in inches.
WIDTH_IN = {"single": 3.487, "double": 7.16}


def use_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 200, "savefig.dpi": 400,
        "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
        "axes.linewidth": 0.5, "lines.linewidth": 0.8,
        "figure.constrained_layout.use": True,
        "savefig.bbox": "standard",
    })


def figsize(width: str = "single", height_in: float | None = None):
    w = WIDTH_IN[width]
    return (w, height_in if height_in is not None else w * 0.62)


def save(fig, path, formats=("pdf", "png")) -> list[Path]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = []
    for fmt in formats:
        q = p.with_name(p.name + "." + fmt)
        fig.savefig(q)
        out.append(q)
    return out


def tracks(ax, xy, color, lw=0.35, alpha=0.75, zorder=3, rasterize_over=400):
    """Draw a set of trajectories as one collection.

    A collection rather than a loop of ``plot`` calls, so the PDF holds one
    object instead of thousands.
    """
    lc = LineCollection(list(xy), colors=color, linewidths=lw, alpha=alpha,
                        zorder=zorder)
    if len(xy) > rasterize_over:
        lc.set_rasterized(True)
    ax.add_collection(lc)
    return lc


def north_arrow(ax, x=0.91, y=0.80, size=0.085, fontsize=5.6):
    c = COLORS["neutral_dark"]
    ax.annotate("", xy=(x, y + size), xytext=(x, y), xycoords="axes fraction",
                textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=c,
                                mutation_scale=7))
    ax.text(x, y + size + 0.012, "N", transform=ax.transAxes, ha="center",
            va="bottom", fontsize=fontsize, color=c, fontweight="bold")


def scale_bar(ax, length, label=None, x=0.06, y=0.055, fontsize=5.4, lw=1.4):
    """A bar ``length`` data units long, drawn in data coordinates so it stays
    truthful under equal aspect, but positioned in axes fractions."""
    c = COLORS["neutral_dark"]
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    xs, ys = x0 + x * (x1 - x0), y0 + y * (y1 - y0)
    ax.plot([xs, xs + length], [ys, ys], color=c, lw=lw, solid_capstyle="butt",
            zorder=8)
    for xt in (xs, xs + length):
        ax.plot([xt, xt], [ys - 0.008 * (y1 - y0), ys + 0.008 * (y1 - y0)],
                color=c, lw=lw * 0.55, zorder=8)
    ax.text(xs + length / 2, ys + 0.018 * (y1 - y0), label or f"{length:g}",
            ha="center", va="bottom", fontsize=fontsize, color=c, zorder=8)


def occupancy_figure(cfg: dict, report: dict, out_dir: Path, root: Path,
                     reference_mode: bool = True) -> list[Path]:
    """The paper's unconditional occupancy figure.

    One row per airport, four columns: recorded test trajectories and generated
    trajectories drawn **unbinned and unsmoothed**, then two occupancy
    difference maps -- validation minus test, which is the real-to-real
    reference, and generated minus test. The two difference maps share one
    symmetric colour scale and one labelled colourbar, and each is annotated
    with its total-variation distance.
    """
    from model.data import load, load_paper_evaluation
    from model.metrics import MetricSpace, occupancy

    use_style()
    airports = list(report)
    rows = {}
    for airport in airports:
        d = (load_paper_evaluation(cfg, airport, root) if reference_mode else
             load(cfg, airport, root, parts=("train", "val", "test")))
        ev = cfg["evaluation"]
        space = (MetricSpace.from_frozen_edges(d["paths"]["metric_space"])
                 if reference_mode else
                 MetricSpace(d["parts"]["train"], ev["occupancy_bins"],
                             ev["hist_bins"], tuple(ev["edge_percentiles"]),
                             ev["edge_pad_fraction"]))
        generated = np.asarray(
            np.load(root / report[airport]["generated_from"]["path"])["X"],
            np.float64)
        fields = {k: occupancy(v, space) for k, v in
                  (("test", d["parts"]["test"]), ("validation", d["parts"]["val"]),
                   ("generated", generated))}
        m = report[airport]["measures"]["occupancy"]
        rows[airport] = {
            "test": d["parts"]["test"], "generated": generated,
            "extent": (space.x_edges[0] / 1000.0, space.x_edges[-1] / 1000.0,
                       space.y_edges[0] / 1000.0, space.y_edges[-1] / 1000.0),
            # percentage points per cell, as the colourbar label says
            "diff_vt": (fields["validation"] - fields["test"]) * 100.0,
            "diff_gt": (fields["generated"] - fields["test"]) * 100.0,
            "tv_vt": m["validation_vs_test"]["tv"],
            "tv_gt": m["generated_vs_test"]["tv"],
        }

    vmax = float(np.percentile(
        np.concatenate([np.abs(r[k]).ravel() for r in rows.values()
                        for k in ("diff_vt", "diff_gt")]), CLIP_PERCENTILE))

    fig, axes = plt.subplots(len(airports), 4,
                             figsize=figsize("double", height_in=2.0 * len(airports)))
    axes = np.atleast_2d(axes)
    image = None

    for i, airport in enumerate(airports):
        row = rows[airport]
        x0, x1, y0, y1 = row["extent"]

        for column, (key, colour) in enumerate((
                ("test", COLORS["recorded"]),
                ("generated", COLORS["unconditional"]))):
            ax = axes[i, column]
            tracks(ax, [t[:, :2] / 1000.0 for t in row[key]], colour,
                   lw=LINE[airport]["lw"], alpha=LINE[airport]["alpha"],
                   zorder=2, rasterize_over=0)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y0, y1)

        scale_bar(axes[i, 0], 25.0, "25 km")
        north_arrow(axes[i, 0])

        for column, (key, label, value) in enumerate((
                ("diff_vt", r"TV$(V,T)$", row["tv_vt"]),
                ("diff_gt", r"TV$(G,T)$", row["tv_gt"])), start=2):
            ax = axes[i, column]
            image = ax.imshow(
                row[key].T, origin="lower", extent=(x0, x1, y0, y1),
                cmap="RdBu_r",
                norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax),
                interpolation="nearest", rasterized=True)
            ax.text(0.97, 0.04, f"{label} {value:.3f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=5.8,
                    color=COLORS["neutral_dark"],
                    bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="none",
                              alpha=0.85))

        for ax in axes[i]:
            ax.set_aspect("equal")
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
                spine.set_color(COLORS["neutral_light"])
        axes[i, 0].set_ylabel(NAME[airport], fontsize=8.2,
                              color=COLORS["neutral_dark"], labelpad=4)

    for column, title in enumerate((
            "recorded test", "unconditional generated",
            r"validation $-$ test", r"generated $-$ test")):
        axes[0, column].set_title(title, fontsize=6.7, pad=3.0)

    bottom = 0.120
    fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, 1.0 - bottom))
    cax = fig.add_axes([0.35, 0.042, 0.30, 0.020])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal")
    bar.set_label("normalised occupancy difference (% points per cell)",
                  fontsize=5.7, labelpad=2.5)
    bar.ax.xaxis.set_label_position("top")
    bar.ax.tick_params(labelsize=5.5, length=2.0, pad=1.4)
    bar.outline.set_visible(False)

    if not reference_mode:
        fig.suptitle("new sample set, not the published result", fontsize=6.0,
                     color=COLORS["neutral_dark"])

    out = save(fig, out_dir / "unconditional_occupancy")
    plt.close(fig)
    return out


def lighten(color: str, amount: float = 0.55):
    """Blend ``color`` toward white. 0 returns the colour, 1 returns white."""
    import matplotlib.colors as mcolors

    r, g, b = mcolors.to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def kde_curve(values, grid=None, bw=None, n_grid: int = 512, n_bins: int = 4096):
    """Gaussian KDE on a grid, by binning and convolving.

    The same curve a per-sample kernel sum would give, at linear rather than
    quadratic cost -- which matters here, where one panel summarises millions
    of one-second intervals and the direct method does not finish.
    """
    from scipy.ndimage import gaussian_filter1d

    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if v.size < 2:
        raise ValueError("need at least two finite values")
    if grid is None:
        lo, hi = np.percentile(v, [0.1, 99.9])
        pad = 0.08 * (hi - lo or 1.0)
        grid = np.linspace(lo - pad, hi + pad, n_grid)
    lo, hi = float(grid[0]), float(grid[-1])

    sigma = float(np.std(v, ddof=1)) * v.size ** (-1.0 / 5.0)   # Scott's rule
    if bw:
        sigma *= bw
    if sigma <= 0:
        raise ValueError("zero bandwidth; the values are constant")

    span = 4.0 * sigma
    edges = np.linspace(lo - span, hi + span, n_bins + 1)
    counts, _ = np.histogram(v, bins=edges)
    width = edges[1] - edges[0]
    dens = gaussian_filter1d(counts.astype(float), sigma / width,
                             mode="constant") / (v.size * width)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return grid, np.interp(grid, centres, dens)


def density(ax, values, color, label=None, linestyle="-", lw=1.1, fill=0.16,
            grid=None, zorder=3):
    """A filled KDE curve: the default way to draw a continuous distribution.

    A step histogram fine enough to show the shape also shows its binning, and
    three of them in one panel read as a thicket.
    """
    g, d = kde_curve(values, grid=grid)
    if fill:
        ax.fill_between(g, 0, d, color=lighten(color, 1 - fill), lw=0,
                        zorder=zorder - 1)
    line, = ax.plot(g, d, color=color, linestyle=linestyle, lw=lw, label=label,
                    zorder=zorder)
    ax.set_ylim(bottom=0)
    return line, g, d


def motion_figure(summaries: dict, pooled: dict, out_dir: Path,
                  airport: str, reference_mode: bool = True,
                  series=None, stem: str = "unconditional_motion",
                  reference_series: str = "recorded validation") -> list[Path]:
    """The paper's motion distributions for one airport.

    Four panels, one per quantity. Solid filled curves are the smoothed 1 Hz
    analysis; the dotted curve is the same quantity without smoothing, so the
    reader can see how much of the shape is the filter. The grid is set from
    the recorded-validation spread, so all three populations are drawn on one
    ruler rather than each on its own.
    """
    from model.motion import KIN

    use_style()
    if series is None:
        series = (("recorded validation", COLORS["recorded_validation"]),
                  ("recorded test", COLORS["recorded_test"]),
                  ("generated", COLORS["unconditional"]))

    fig, axes = plt.subplots(2, 2, figsize=figsize("double", height_in=4.35),
                             layout="none")
    for ax, (key, label, fmt) in zip(axes.flat, KIN):
        lo, hi = np.percentile(pooled[reference_series]["smoothed"][key],
                               [0.5, 99.5])
        pad = 0.15 * (hi - lo)
        grid = np.linspace(lo - pad, hi + pad, 512)
        peaks = []
        for name, colour in series:
            v = pooled[name]["smoothed"][key]
            p = np.percentile(v, [5, 50, 95])
            _l, _g, d = density(
                ax, v, colour, grid=grid, fill=0.12,
                label=f"{name}   {fmt.format(p[1])}   "
                      f"[{fmt.format(p[0])}, {fmt.format(p[2])}]")
            peaks.append(float(np.nanmax(d)))
            ax.axvline(p[1], color=colour, lw=0.8, linestyle=(0, (3, 2)))
        for name, colour in series:
            _l, _g, d = density(ax, pooled[name]["raw"][key], colour, grid=grid,
                                fill=0.0, lw=0.5, linestyle=(0, (1, 2)),
                                zorder=2)
            peaks.append(float(np.nanmax(d)))
        ax.set_xlim(grid[0], grid[-1])
        ax.set_xlabel(label)
        ax.set_ylabel("density")
        # Headroom measured from the density curves only: ax.get_lines() would
        # also pick up the median axvline, whose ydata is [0, 1] in blended
        # coordinates, and that would set the limit to 1 on a panel whose
        # densities peak near 8e-4.
        if peaks:
            ax.set_ylim(0.0, max(peaks) * 1.65)
        leg = ax.legend(loc="upper right", fontsize=5.2,
                        title="median and 5-95 % — solid smoothed, dotted raw",
                        title_fontsize=4.8, labelspacing=0.25, borderpad=0.35,
                        handlelength=1.4)
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_alpha(0.85)
        leg.get_frame().set_edgecolor("#DDDDDD")
        leg.get_frame().set_linewidth(0.4)

    title = f"{NAME[airport]} motion distributions"
    if not reference_mode:
        title += " — new sample set, not the published result"
    fig.suptitle(title, fontsize=7.0)
    # Fixed margins avoid backend-dependent constrained-layout clipping of
    # the left density labels (notably LSZH). The canvas size is unchanged.
    fig.set_layout_engine("none")
    fig.subplots_adjust(left=0.10, right=0.985, bottom=0.105, top=0.94,
                        wspace=0.26, hspace=0.36)
    out = save(fig, out_dir / f"{stem}_{airport}")
    plt.close(fig)
    return out


def equal_square(ax, cx: float, cy: float, half: float) -> None:
    """Centre an equal-aspect map panel, with no Cartesian grid."""
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.grid(False)


def holding_sweep_figure(cfg: dict, samples, probabilities: dict,
                         threshold: float, data: dict, out_dir: Path,
                         reference_mode: bool = True) -> list[Path]:
    """Zurich traffic across the guidance sweep.

    One panel per condition, recorded validation first. Within a panel the
    flights the evaluator calls holding are drawn strongly and the rest faintly,
    so the change with guidance strength is visible as a change in the traffic
    rather than only as a number. The recorded panel uses the manually
    corrected labels; the generated panels use the clean evaluator, which had
    no part in producing them.

    Every panel draws the **same** row indices, so a row is the same underlying
    noise draw at every scale.
    """
    from model.seeding import substream

    use_style()
    h = cfg["holding"]
    scales = [s for s in h["sweep"]["scales"] if f"scale_{s:g}" in probabilities]
    shown = [s for s in (0.0, 0.3, 32.0) if s in scales] or scales[:3]
    half_km, n_drawn = 90.0, 150
    seed = cfg["seed"]

    n_total = len(samples[f"scale_{shown[0]:g}"])
    subset = np.sort(substream(seed, "sweep_panels/subset").choice(
        n_total, size=min(n_drawn, n_total), replace=False))

    val = np.asarray(data["parts"]["val"], np.float64)
    val_holding = np.asarray(data["holding"]["val"], bool)
    rec_rows = np.sort(substream(seed, "sweep_panels/recorded").choice(
        len(val), size=min(n_drawn, len(val)), replace=False))

    entries = [(val[rec_rows], val_holding[rec_rows], COLORS["recorded"],
                f"recorded validation\n{val_holding.mean() * 100:.2f}% curated "
                f"holdings")]
    for scale in shown:
        key = f"scale_{scale:g}"
        traj = np.asarray(samples[key], np.float64)[subset]
        p = np.asarray(probabilities[key])
        hold = p[subset] >= threshold
        colour = COLORS["unconditional"] if scale == 0 else "#d1660f"
        label = "unguided" if scale == 0 else rf"$s_h={scale:g}$"
        entries.append((traj, hold, colour,
                        f"{label}\n{(p >= threshold).mean() * 100:.2f}% holdings"))

    fig, axes = plt.subplots(1, len(entries),
                             figsize=figsize("double", height_in=1.82))
    for i, (ax, (traj, hold, colour, title)) in enumerate(zip(axes, entries)):
        faint = [t[:, :2] / 1000.0 for t in traj[~hold]]
        strong = [t[:, :2] / 1000.0 for t in traj[hold]]
        if faint:
            tracks(ax, faint, lighten(colour, 0.72), lw=0.22, alpha=0.85, zorder=2)
        if strong:
            tracks(ax, strong, colour, lw=0.5, alpha=0.9, zorder=3)
        equal_square(ax, 0.0, 0.0, half_km)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
            spine.set_color(COLORS["neutral_light"])
        ax.set_title(title, fontsize=6.4, color=COLORS["neutral_dark"], pad=2.5)
        if i == 0:
            scale_bar(ax, 25.0, "25 km", x=0.05, y=0.05, fontsize=5.6, lw=1.4)
            north_arrow(ax, x=0.90, y=0.78, size=0.11, fontsize=5.8)

    if not reference_mode:
        fig.suptitle("new sweep, not the published result", fontsize=6.0,
                     color=COLORS["neutral_dark"])
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 1.0))
    out = save(fig, out_dir / "holding_sweep_lszh")
    plt.close(fig)
    return out
