"""Runway population diagnostics, preserving the saved paper definitions."""
import numpy as np

def occupancy_difference(gen: np.ndarray, ref: np.ndarray, bins: int = 128) -> dict:
    """Signed occupancy difference against recorded flights to the same runway.

    The same construction as the Stage 2 diagnostic: one fixed grid over the
    recorded extent, each field normalised by its own population's total sample
    count, and a total-variation distance that counts escaped mass as one extra
    bin.
    """
    r = np.asarray(ref, np.float64)[:, :, :2] / 1000.0
    g = np.asarray(gen, np.float64)[:, :, :2] / 1000.0
    p = r.reshape(-1, 2)
    lo, hi = p.min(axis=0), p.max(axis=0)
    centre, half = 0.5 * (lo + hi), float((hi - lo).max()) / 2.0
    rng = [[centre[0] - half, centre[0] + half], [centre[1] - half, centre[1] + half]]

    def fld(a):
        q = a.reshape(-1, 2)
        c, _, _ = np.histogram2d(q[:, 0], q[:, 1], bins=bins, range=rng)
        return c / len(q), 1.0 - c.sum() / len(q)

    f_r, out_r = fld(r)
    f_g, out_g = fld(g)
    tv = 0.5 * (float(np.abs(f_g - f_r).sum()) + abs(out_g - out_r))
    return {"grid": f"{bins}x{bins}", "extent_km": rng,
            "total_variation": tv,
            "fraction_outside": {"recorded": out_r, "generated": out_g}}


def final_heading(traj):
    delta = traj[:, -1, :2] - traj[:, -6, :2]
    return np.degrees(np.arctan2(delta[:, 0], delta[:, 1])) % 360.


def angular_difference(a, b):
    return (np.asarray(a) - np.asarray(b) + 180.) % 360. - 180.


def assign_runways(traj, runways):
    """Nearest heading-compatible threshold; NO distance cutoff, not landing success."""
    names = sorted(runways)
    # Preserve the original kilometre arithmetic for the diagnostic.
    thresholds = np.array([runways[n]["threshold_xy_m"] for n in names]) / 1000.
    headings = np.array([runways[n]["heading_deg"] for n in names])
    distances = np.linalg.norm(traj[:, -1, :2, None] / 1000. - thresholds.T[None], axis=1)
    eligible = np.abs(angular_difference(final_heading(traj)[:, None], headings)) <= 20.
    distances = np.where(eligible, distances, np.inf)
    assigned = np.array(names)[distances.argmin(1)].astype("<U8")
    assigned[~np.isfinite(distances.min(1))] = "UNK"
    return assigned


def counts(assigned):
    return {str(k): int(v) for k, v in zip(*np.unique(assigned, return_counts=True))}
