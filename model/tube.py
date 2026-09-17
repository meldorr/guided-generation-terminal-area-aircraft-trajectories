"""Soft passage-tube guidance: fly *through* a corridor, not *to* a point.

Ported unchanged from the accepted paper implementation. The loss encourages
passage through a corridor on the 18C centreline; nothing is replaced.

THE COST
--------
Evaluated on the model's **predicted clean trajectory** ``x0`` at every reverse
step, through the differentiable hook ``DDPM.sample`` already carries, and
minimised --- the sampler subtracts ``posterior_variance * grad`` from the mean.

Three terms, exactly as the reference implementation:

1. the mean of the **three smallest** squared distances from the candidate
   points to the finite rectangle. Three rather than one, because a single
   nearest point can clip a corner; asking for three encourages the path to
   spend time inside;
2. an **upstream gate** 5 km before the threshold and a **downstream gate** 3 km
   before it, each a soft 250 m radius, added with weight 0.5;
3. the gates are searched over **different index ranges** --- upstream among the
   earlier candidates, downstream among the later ones, separated by six
   indices --- so the passage is encouraged in the runway direction rather than
   backwards.

WHAT IS NOT CONSTRAINED
-----------------------
Altitude and elapsed time do not enter the cost directly. Its direct x0
gradient is zero in those channels. The sampler differentiates through the
denoiser, so this does NOT assert a zero gradient in the noisy input channels.
There is no separate endpoint penalty. No trajectories are filtered.

DETERMINISM
-----------
The cost draws no random numbers, so guided and unguided sampling consume the
generator identically and scale 0 is bit-identical to ordinary frozen sampling.
A test asserts both.
"""
from __future__ import annotations

import numpy as np
import torch

#: The frozen Stage 4.1 tube, in metres before the published threshold.
START_M = 5000.0
END_M = 3000.0
HALF_WIDTH_M = 50.0
GATE_RADIUS_M = 250.0
FINAL_WINDOW = 30
GATE_SEPARATION = 6
N_NEAREST = 3
GATE_WEIGHT = 0.5

#: The endpoint region is a SEPARATE measurement, not part of the cost.
ENDPOINT_FROM_M = 0.0
ENDPOINT_TO_M = 1500.0


def axes(heading_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Along-runway and cross-runway unit vectors in the map frame."""
    h = np.deg2rad(float(heading_deg))
    u = np.array([np.sin(h), np.cos(h)])
    return u, np.array([u[1], -u[0]])


def tube_cost(scaler, threshold_xy, heading_deg, start_m: float = START_M,
              end_m: float = END_M, half_width_m: float = HALF_WIDTH_M,
              final_window: int = FINAL_WINDOW,
              gate_radius_m: float = GATE_RADIUS_M,
              gate_separation: int = GATE_SEPARATION,
              n_nearest: int = N_NEAREST, gate_weight: float = GATE_WEIGHT):
    """Build the differentiable passage cost in the scaler's standardised space.

    The geometry is converted once, here: x and y share a scale in the Stage 1
    scaler, so a single ``xy_std`` converts every distance and the rectangle
    stays a rectangle.
    """
    std = float(scaler.xy_std)
    mean = float(scaler.xy_mean)
    threshold = torch.tensor((np.asarray(threshold_xy) - mean) / std,
                             dtype=torch.float32)
    u_np, v_np = axes(heading_deg)
    u = torch.tensor(u_np, dtype=torch.float32)
    v = torch.tensor(v_np, dtype=torch.float32)
    lo, hi = -start_m / std, -end_m / std
    width = half_width_m / std
    gate_radius = gate_radius_m / std

    def cost(x0: torch.Tensor, _xt: torch.Tensor, _step: int) -> torch.Tensor:
        dev = x0.device
        q = x0[:, :2, -final_window:].transpose(1, 2)          # (B, W, 2)
        rel = q - threshold.to(dev)
        along = (rel * u.to(dev)).sum(-1)
        cross = (rel * v.to(dev)).sum(-1)

        cross_excess = torch.relu(cross.abs() - width)
        along_excess = torch.relu(lo - along) + torch.relu(along - hi)
        rectangle_d2 = cross_excess.square() + along_excess.square()
        three_points = torch.topk(rectangle_d2, k=n_nearest, dim=1,
                                  largest=False).values.mean(1)

        up = threshold.to(dev) + lo * u.to(dev)
        down = threshold.to(dev) + hi * u.to(dev)
        up_d = torch.linalg.vector_norm(q[:, :-gate_separation] - up, dim=-1)
        down_d = torch.linalg.vector_norm(q[:, gate_separation:] - down, dim=-1)
        up_gate = torch.relu(up_d.min(1).values - gate_radius).square()
        down_gate = torch.relu(down_d.min(1).values - gate_radius).square()
        return three_points + gate_weight * (up_gate + down_gate)

    return cost


def passage(traj: np.ndarray, threshold_xy, heading_deg,
            start_m: float = START_M, end_m: float = END_M,
            half_width_m: float = HALF_WIDTH_M,
            gate_radius_m: float = GATE_RADIUS_M) -> dict:
    """Measure passage in physical units: inside counts and ordered traversal.

    ``ordered`` requires a sample within the upstream gate and a **later**
    sample within the downstream gate, so a flight that crosses the corridor
    backwards or clips only one end does not count.

Evaluation uses ALL stored points, and 500 m along by 100 m across gate
rectangles, as in the paper's saved evaluation. These are distinct from the
circular 250 m loss gates searched within the final-30 index windows.
    """
    g = np.asarray(traj, np.float64)
    u, v = axes(heading_deg)
    rel = g[:, :, :2] - np.asarray(threshold_xy)[None, None]
    along, cross = rel @ u, rel @ v

    inside = ((along >= -start_m) & (along <= -end_m)
              & (np.abs(cross) <= half_width_m))
    n_inside = inside.sum(1)

    ordered = np.zeros(len(g), bool)
    for i, (aa, cc) in enumerate(zip(along, cross)):
        up = np.flatnonzero((np.abs(aa + start_m) <= gate_radius_m)
                            & (np.abs(cc) <= half_width_m))
        down = np.flatnonzero((np.abs(aa + end_m) <= gate_radius_m)
                              & (np.abs(cc) <= half_width_m))
        ordered[i] = bool(len(up) and len(down) and down.max() > up.min())

    end_ok = ((along[:, -1] >= -ENDPOINT_TO_M) & (along[:, -1] <= ENDPOINT_FROM_M)
              & (np.abs(cross[:, -1]) <= half_width_m))
    return {"inside_counts": n_inside, "ordered": ordered,
            "endpoint_in_region": end_ok, "along": along, "cross": cross}
