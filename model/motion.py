"""The paper's motion analysis: 1 Hz interpolation, smoothing, differentiation.

This is the processing behind the reported speed, acceleration, turn-rate and
vertical-rate distributions, and it is **not** the same thing as differencing
the stored 200 points.

WHY NOT JUST DIFFERENCE THE STORED POINTS
------------------------------------------
A prepared trajectory has 200 samples spread over its own duration, so the
interval between them runs from about 3 s to 17 s depending on how long the
flight was. Differencing them directly gives a speed averaged over whatever
that flight's interval happens to be, and an acceleration divided by it twice.
Two flights with identical motion but different durations then land in
different places in the distribution, and the distribution is partly a picture
of flight duration.

Interpolating to a common 1 Hz grid first removes that. Smoothing with a
Savitzky-Golay filter before differentiating removes the sampling noise that
differentiation would otherwise amplify -- twice over, for acceleration.

``model.metrics.kinematics`` keeps the direct differencing, because the sealed
held-out evaluation used it and those numbers have to stay reproducible. It is
a diagnostic, not the paper's motion analysis.

THE TURN-RATE GATE
------------------
Heading is undefined when an aircraft is not moving, and nearly undefined when
it barely is: a metre of lateral noise over a metre of travel is a large
apparent turn. Intervals below :data:`MIN_TURN_SPEED_MPS` are therefore left
out of the turn-rate distribution rather than contributing nonsense to it.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import savgol_filter

HZ = 1.0
SAVGOL_WINDOW_S = 11
SAVGOL_ORDER = 3
MIN_TURN_SPEED_MPS = 1.0

METHOD = (f"resampled to {HZ:.0f} Hz, Savitzky-Golay {SAVGOL_WINDOW_S} s / "
          f"order {SAVGOL_ORDER}, then differentiated; turn rate omitted "
          f"below {MIN_TURN_SPEED_MPS:.0f} m/s")

#: The four quantities, with the label and number format the figure uses.
KIN = [("speed_mps", "speed (m/s)", "{:.0f}"),
       ("accel_mps2", "acceleration (m/s$^2$)", "{:.2f}"),
       ("turn_rate_dps", "turn rate (deg/s)", "{:.2f}"),
       ("vertical_rate_fpm", "vertical rate (ft/min)", "{:,.0f}")]

NAMES = [k for k, _, _ in KIN]


def resample_1hz(traj: np.ndarray) -> list[np.ndarray]:
    """Per flight, ``(M, 4)`` on a 1 s grid: x, y, z, t. Ragged by design.

    A flight whose clock does not strictly increase is skipped rather than
    interpolated, and so is one too short to filter.
    """
    out = []
    for f in np.asarray(traj, np.float64):
        t = f[:, 3]
        if not np.all(np.diff(t) > 0):
            continue                       # cannot interpolate a stalled clock
        grid = np.arange(0.0, float(t[-1]) + 1e-9, 1.0 / HZ)
        if len(grid) < SAVGOL_WINDOW_S + 2:
            continue
        out.append(np.stack([np.interp(grid, t, f[:, c]) for c in (0, 1, 2)]
                            + [grid], axis=1))
    return out


def smooth(series: np.ndarray) -> np.ndarray:
    """Savitzky-Golay, shortening the window for a series too short for it."""
    w = min(SAVGOL_WINDOW_S, len(series) - (1 - len(series) % 2))
    if w <= SAVGOL_ORDER:
        return series
    if w % 2 == 0:
        w -= 1
    return savgol_filter(series, w, SAVGOL_ORDER)


def kinematics_1hz(flights: list[np.ndarray], apply_smoothing: bool = True
                   ) -> dict[str, np.ndarray]:
    """Derivatives of the 1 Hz series, pooled over flights.

    The grid step is exactly 1 s, so a difference is already a rate and no
    division is needed -- which is the point of resampling first.
    """
    acc: dict[str, list] = {k: [] for k in NAMES}
    for f in flights:
        x, y, z = f[:, 0], f[:, 1], f[:, 2]
        if apply_smoothing:
            x, y, z = smooth(x), smooth(y), smooth(z)
        dx, dy, dz = np.diff(x), np.diff(y), np.diff(z)
        speed = np.hypot(dx, dy)                       # m per 1 s
        heading = np.unwrap(np.arctan2(dy, dx))
        turn = np.degrees(np.diff(heading))
        moving = ((speed[:-1] >= MIN_TURN_SPEED_MPS)
                  & (speed[1:] >= MIN_TURN_SPEED_MPS))
        acc["speed_mps"].append(speed)
        acc["accel_mps2"].append(np.diff(speed))
        acc["turn_rate_dps"].append(turn[moving])
        acc["vertical_rate_fpm"].append(dz * 60.0)
    return {k: np.concatenate(v) if v else np.array([]) for k, v in acc.items()}


def summarise(values: np.ndarray) -> dict:
    """Median, 5th and 95th percentile, and the interquartile range."""
    p = np.percentile(values, [5, 50, 95])
    return {"median": float(p[1]), "p5": float(p[0]), "p95": float(p[2]),
            "iqr": [float(q) for q in np.percentile(values, [25, 75])]}


def motion_summary(traj: np.ndarray) -> dict:
    """The reported summary of one population's motion distributions."""
    flights = resample_1hz(traj)
    k = kinematics_1hz(flights, apply_smoothing=True)
    return {"n_flights": int(len(np.asarray(traj))),
            "n_flights_resampled": len(flights),
            "statistics": {name: summarise(k[name]) for name in NAMES}}
