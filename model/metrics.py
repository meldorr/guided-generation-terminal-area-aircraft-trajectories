"""The frozen measurement ruler and the four reported distributions.

Bins are derived from the **training** split and frozen before anything is
scored. Choosing them from the data being compared would let a degenerate
generated set define its own support and score well. Values outside the frozen
range are clipped into the edge bins rather than dropped, so a model that
flies off the map is penalised rather than silently ignored.

Distances are Jensen-Shannon *distances* -- the square root of the divergence,
base 2 -- and total variation. JS earns its place by being symmetric, bounded
in [0, 1], and finite when one distribution puts mass where the other puts
none, which happens constantly with generated data.

Everything is measured in physical units. A scaler is per-airport and
per-seed, so comparing in model space would compare scalers as much as
trajectories.
"""
from __future__ import annotations

import numpy as np

X, Y, Z, T = 0, 1, 2, 3
EPS = 1e-12


def normalise(counts: np.ndarray) -> np.ndarray:
    total = counts.sum()
    if total <= 0:
        raise ValueError("empty histogram; nothing to normalise")
    return counts.astype(np.float64) / total


def js_distance(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon distance in [0, 1], base 2."""
    p, q = normalise(np.asarray(p)), normalise(np.asarray(q))
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        kl_pm = np.sum(np.where(p > 0, p * np.log2((p + EPS) / (m + EPS)), 0.0))
        kl_qm = np.sum(np.where(q > 0, q * np.log2((q + EPS) / (m + EPS)), 0.0))
    return float(np.sqrt(max(0.5 * (kl_pm + kl_qm), 0.0)))


def total_variation(p: np.ndarray, q: np.ndarray) -> float:
    return float(0.5 * np.abs(normalise(p) - normalise(q)).sum())


def edges_from(values, bins: int, lo_pct=0.5, hi_pct=99.5,
               pad_fraction=0.05) -> np.ndarray:
    """Frozen bin edges from the training split, with a margin.

    Percentiles rather than min/max: one outlier flight would otherwise
    stretch the range and leave every real bin empty.
    """
    v = np.asarray(values, np.float64).ravel()
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    pad = pad_fraction * (hi - lo if hi > lo else 1.0)
    return np.linspace(lo - pad, hi + pad, bins + 1)


def hist1d(values, edges) -> np.ndarray:
    v = np.clip(np.asarray(values, np.float64).ravel(), edges[0], edges[-1])
    return np.histogram(v, bins=edges)[0]


def hist2d(xs, ys, xedges, yedges) -> np.ndarray:
    x = np.clip(np.asarray(xs, np.float64).ravel(), xedges[0], xedges[-1])
    y = np.clip(np.asarray(ys, np.float64).ravel(), yedges[0], yedges[-1])
    return np.histogram2d(x, y, bins=[xedges, yedges])[0]


class MetricSpace:
    """Bin edges for the four reported distributions, derived from TRAIN only."""

    def __init__(self, train: np.ndarray, occupancy_bins: int = 120,
                 hist_bins: int = 80, percentiles=(0.5, 99.5),
                 pad_fraction: float = 0.05):
        train = np.asarray(train, np.float64)
        lo, hi = percentiles
        kw = dict(lo_pct=lo, hi_pct=hi, pad_fraction=pad_fraction)
        self.occupancy_bins = occupancy_bins
        self.hist_bins = hist_bins
        self.x_edges = edges_from(train[:, :, X], occupancy_bins, **kw)
        self.y_edges = edges_from(train[:, :, Y], occupancy_bins, **kw)
        self.start_x_edges = edges_from(train[:, 0, X], hist_bins, **kw)
        self.start_y_edges = edges_from(train[:, 0, Y], hist_bins, **kw)
        self.z_edges = edges_from(train[:, :, Z], hist_bins, **kw)
        self.duration_edges = edges_from(train[:, -1, T], hist_bins, **kw)
        # End-position and endpoint-dispersion rulers are deliberately absent:
        # the paper reports neither, and they are retained diagnostics only.
        k = kinematics(train)
        self.kin_edges = {name: edges_from(v[np.isfinite(v)], hist_bins, **kw)
                          for name, v in k.items()}

    @classmethod
    def from_frozen_edges(cls, path) -> "MetricSpace":
        """Restore a training-derived ruler without distributing train flights.

        The paper-artifacts deposit contains these edges for the fixed paper
        evaluation only.  A fresh audit must still construct the ruler from a
        downloaded training split with :class:`MetricSpace` above.
        """
        saved = np.load(path)
        obj = cls.__new__(cls)
        obj.x_edges = np.asarray(saved["x_edges"], np.float64)
        obj.y_edges = np.asarray(saved["y_edges"], np.float64)
        obj.start_x_edges = np.asarray(saved["start_x_edges"], np.float64)
        obj.start_y_edges = np.asarray(saved["start_y_edges"], np.float64)
        obj.z_edges = np.asarray(saved["z_edges"], np.float64)
        obj.duration_edges = np.asarray(saved["duration_edges"], np.float64)
        obj.kin_edges = {name: np.asarray(saved[f"kin_{name}"], np.float64)
                         for name in MOTION}
        obj.occupancy_bins = len(obj.x_edges) - 1
        obj.hist_bins = len(obj.z_edges) - 1
        return obj

    def summary(self) -> dict:
        def span(e):
            return [float(e[0]), float(e[-1])]
        return {"occupancy_bins": self.occupancy_bins,
                "hist_bins": self.hist_bins,
                "x_edges_m": span(self.x_edges), "y_edges_m": span(self.y_edges),
                "start_x_edges_m": span(self.start_x_edges),
                "start_y_edges_m": span(self.start_y_edges),
                "z_edges_ft": span(self.z_edges),
                "duration_edges_s": span(self.duration_edges),
                "kinematic_edges": {k: span(v) for k, v in self.kin_edges.items()},
                "derived_from": "training split only"}


def occupancy(traj: np.ndarray, space: MetricSpace) -> np.ndarray:
    """All trajectory points, on the shared grid, normalised by their own total."""
    traj = np.asarray(traj, np.float64)
    counts = hist2d(traj[:, :, X], traj[:, :, Y], space.x_edges, space.y_edges)
    expected = traj.shape[0] * traj.shape[1]
    if int(counts.sum()) != expected:
        raise AssertionError(
            f"{int(counts.sum())} binned points against {expected} trajectory "
            "points; the histogram is expected to clip, not discard")
    return normalise(counts)


def start_positions(traj: np.ndarray, space: MetricSpace) -> np.ndarray:
    traj = np.asarray(traj, np.float64)
    return normalise(hist2d(traj[:, 0, X], traj[:, 0, Y],
                            space.start_x_edges, space.start_y_edges))


def durations(traj: np.ndarray, space: MetricSpace) -> np.ndarray:
    """Final elapsed time, one value per flight."""
    return normalise(hist1d(np.asarray(traj, np.float64)[:, -1, T],
                            space.duration_edges))


def altitudes(traj: np.ndarray, space: MetricSpace) -> np.ndarray:
    """Every altitude sample of every trajectory."""
    return normalise(hist1d(np.asarray(traj, np.float64)[:, :, Z],
                            space.z_edges))


def motion(traj: np.ndarray, space: MetricSpace) -> dict:
    """The four motion distributions, each on its frozen training-derived edges."""
    k = kinematics(traj)
    return {name: normalise(hist1d(k[name][np.isfinite(k[name])], edges))
            for name, edges in space.kin_edges.items()}


#: The four spatial and scalar distributions the paper tabulates, in its order.
MEASURES = {"occupancy": occupancy, "start": start_positions,
            "duration": durations, "altitude": altitudes}

#: The motion distributions, reported alongside as Jensen-Shannon distances.
MOTION = ("speed_mps", "accel_mps2", "turn_rate_dps", "vertical_rate_fpm")


def distances(populations: dict, space: MetricSpace) -> dict:
    """Every reported measure, for every reported comparison.

    ``populations`` maps ``generated``, ``validation`` and ``test`` to
    (N, T, 4) physical-unit arrays.
    """
    pairs = {"generated_vs_validation": ("generated", "validation"),
             "generated_vs_test": ("generated", "test"),
             "validation_vs_test": ("validation", "test")}
    out = {}
    for name, measure in MEASURES.items():
        fields = {k: measure(v, space) for k, v in populations.items()}
        out[name] = {
            label: {"js": js_distance(fields[a], fields[b]),
                    "tv": total_variation(fields[a], fields[b])}
            for label, (a, b) in pairs.items()}

    motions = {k: motion(v, space) for k, v in populations.items()}
    for name in MOTION:
        out[name] = {
            label: {"js": js_distance(motions[a][name], motions[b][name]),
                    "tv": total_variation(motions[a][name], motions[b][name])}
            for label, (a, b) in pairs.items()}
    return out


# ------------------------------------------------------------ kinematics ---
#: Feet to metres, for the altitude channel.
FT_TO_M = 0.3048


def kinematics(traj: np.ndarray) -> dict:
    """Speed, acceleration, turn rate and vertical rate, in physical units.

    Derived from position and time, which is why the prepared arrays carry no
    recorded groundspeed or track: the two source datasets use opposite track
    conventions, and a derived quantity is the same construction everywhere.
    """
    traj = np.asarray(traj, np.float64)
    dt = np.diff(traj[:, :, T], axis=1)
    dt = np.where(np.abs(dt) < 1e-6, np.nan, dt)          # guard, not a filter
    dx = np.diff(traj[:, :, X], axis=1)
    dy = np.diff(traj[:, :, Y], axis=1)
    dz = np.diff(traj[:, :, Z], axis=1)

    speed = np.hypot(dx, dy) / dt                          # m/s
    heading = np.arctan2(dy, dx)
    dheading = np.diff(np.unwrap(heading, axis=1), axis=1)
    turn_rate = np.degrees(dheading) / dt[:, 1:]           # deg/s
    accel = np.diff(speed, axis=1) / dt[:, 1:]             # m/s^2
    vertical_rate = dz / dt * 60.0                         # ft/min
    return {"speed_mps": speed, "accel_mps2": accel,
            "turn_rate_dps": turn_rate, "vertical_rate_fpm": vertical_rate}


def time_monotonic_fraction(traj: np.ndarray) -> float:
    """Fraction of flights whose elapsed time strictly increases throughout."""
    dt = np.diff(np.asarray(traj, np.float64)[:, :, T], axis=1)
    return float((dt > 0).all(axis=1).mean())


# ------------------------------------------ memorisation and diversity -----
def spatial_metres(traj: np.ndarray) -> np.ndarray:
    """(N, T, 4) -> (N, T*3) in metres: x, y and z, with z converted.

    Time is deliberately excluded; it is measured separately. Altitude arrives
    in feet and is converted, because 1,000 ft and 1,000 m are not the same
    displacement and a distance treating them alike would weight the vertical
    axis by a factor of three.
    """
    t = np.asarray(traj, np.float64)
    return np.concatenate(
        [t[:, :, X], t[:, :, Y], t[:, :, Z] * FT_TO_M], axis=1)


def trajectory_rms_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Root-mean-square spatial separation between paired trajectories, metres.

    The mean over time is what makes it a physical distance rather than a
    number that grows with the sampling rate.
    """
    fa, fb = spatial_metres(a), spatial_metres(b)
    n_time = np.asarray(a).shape[1]
    return np.sqrt(((fa - fb) ** 2).sum(axis=1) / n_time)


def nearest_neighbour_distance(query: np.ndarray, reference: np.ndarray,
                               chunk: int = 512) -> np.ndarray:
    """For each query trajectory, the RMS distance to its closest reference one.

    A screen for copying, not a proof of its absence. A model that reproduced
    its training data would give generated trajectories whose nearest training
    neighbour is far closer than a held-out real flight's is, so a much
    smaller distance is evidence of a problem. The converse does not follow:
    a distance at or above the recorded one rules out near-duplicate copying
    and nothing more. A model can recombine memorised fragments, or collapse
    onto a few routes, without any generated trajectory sitting close to a
    particular training one.

    float64 and a shared centre are both necessary. Coordinates reach 1e5 m, so
    the expansion |a-b|^2 = |a|^2 + |b|^2 - 2a.b loses every digit that matters
    in float32 and an exact copy comes back hundreds of metres away.
    """
    q = spatial_metres(query)
    r = spatial_metres(reference)
    n_time = np.asarray(query).shape[1]
    centre = r.mean(axis=0, keepdims=True)
    q, r = q - centre, r - centre
    qn = (q ** 2).sum(1)[:, None]
    rn = (r ** 2).sum(1)[None, :]
    out = np.empty(len(q), np.float64)
    for i in range(0, len(q), chunk):
        d2 = qn[i:i + chunk] + rn - 2.0 * (q[i:i + chunk] @ r.T)
        out[i:i + chunk] = np.sqrt(np.maximum(d2.min(axis=1), 0.0) / n_time)
    return out


def diversity(traj: np.ndarray, n_pairs: int, rng) -> float:
    """Mean spatial RMS distance between random distinct pairs, in metres.

    Collapse drives it to zero. The same distance as the neighbour check, so
    the two numbers are comparable with each other and with a runway
    separation.
    """
    traj = np.asarray(traj)
    n = len(traj)
    if n < 2:
        raise ValueError("need at least two trajectories")
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    return float(trajectory_rms_distance(traj[i], traj[j]).mean())
