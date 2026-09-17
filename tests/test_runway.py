"""The Stage 4.1 passage tube: geometry, ordering, and what stays free.

The load-bearing claims are that scale 0 is ordinary frozen sampling bit for
bit, that the cost draws no randomness so every scale sees the same noise, and
that nothing but x and y is touched.
"""
from __future__ import annotations

import numpy as np
import pytest
import json
from pathlib import Path

torch = pytest.importorskip("torch")

from model.tube import (END_M, HALF_WIDTH_M, START_M, axes, passage,
                               tube_cost)
from model.ddpm import DDPM


class Scaler:
    """The two fields the tube conversion needs."""
    xy_mean = 0.0
    xy_std = 1000.0


THRESHOLD = (0.0, 0.0)
HEADING = 180.0                       # due south: u = (0, -1), v = (-1, 0)


def straight_through(n_time: int = 200, cross_m: float = 0.0,
                     reverse: bool = False, stop_early: bool = False):
    """A flight running down the centreline through the tube."""
    u, v = axes(HEADING)
    along = np.linspace(-9000.0, 0.0 if not stop_early else -3500.0, n_time)
    if reverse:
        along = along[::-1]
    xy = along[:, None] * u[None] + cross_m * v[None]
    z = np.full(n_time, 3000.0)
    t = np.linspace(0.0, 1200.0, n_time)
    return np.concatenate([xy, z[:, None], t[:, None]], axis=1)[None]


class TinyDenoiser(torch.nn.Module):
    def __init__(self, channels: int = 4):
        super().__init__()
        self.conv = torch.nn.Conv1d(channels, channels, 3, padding=1)

    def forward(self, x, t):
        return self.conv(x) * (1.0 + 0.001 * t.float()[:, None, None])


def build(timesteps: int = 12):
    torch.manual_seed(0)
    return DDPM(TinyDenoiser(4), timesteps=timesteps)


# ------------------------------------------------------- finite tube geometry --
def test_a_centreline_flight_passes_through_the_tube():
    r = passage(straight_through(), THRESHOLD, HEADING)
    assert r["ordered"][0]
    assert r["inside_counts"][0] >= 2


def test_a_flight_offset_beyond_the_half_width_does_not_pass():
    r = passage(straight_through(cross_m=HALF_WIDTH_M + 30.0), THRESHOLD, HEADING)
    assert not r["ordered"][0]
    assert r["inside_counts"][0] == 0


def test_a_flight_inside_the_half_width_still_passes():
    r = passage(straight_through(cross_m=HALF_WIDTH_M - 10.0), THRESHOLD, HEADING)
    assert r["ordered"][0]


def test_the_tube_is_finite_in_the_along_direction():
    """Points beyond the upstream or downstream limit are outside."""
    u, _ = axes(HEADING)
    far = (np.array([-12000.0, -1000.0])[:, None] * u[None]).reshape(2, 2)
    traj = np.zeros((1, 2, 4))
    traj[0, :, :2] = far
    traj[0, :, 3] = [0.0, 10.0]
    r = passage(traj, THRESHOLD, HEADING)
    assert r["inside_counts"][0] == 0


def test_reversed_passage_is_rejected():
    r = passage(straight_through(reverse=True), THRESHOLD, HEADING)
    assert r["inside_counts"][0] >= 2, "it still crosses the corridor"
    assert not r["ordered"][0], "but downstream is reached before upstream"


def test_incomplete_passage_is_rejected():
    """Stopping between the gates enters the tube but never leaves it."""
    r = passage(straight_through(stop_early=True), THRESHOLD, HEADING)
    assert r["inside_counts"][0] >= 1
    assert not r["ordered"][0]


def test_the_endpoint_region_is_measured_separately_from_passage():
    through = passage(straight_through(), THRESHOLD, HEADING)
    short = passage(straight_through(stop_early=True), THRESHOLD, HEADING)
    assert through["endpoint_in_region"][0]
    assert not short["endpoint_in_region"][0]


# -------------------------------------------------------------------- the cost --
def test_the_cost_is_lower_for_a_flight_that_passes_through():
    cost = tube_cost(Scaler(), THRESHOLD, HEADING)
    good = torch.from_numpy(straight_through()[:, :, :].transpose(0, 2, 1)).float() / 1000.0
    bad = torch.from_numpy(
        straight_through(cross_m=4000.0)[:, :, :].transpose(0, 2, 1)).float() / 1000.0
    t = torch.zeros(1, dtype=torch.long)
    assert cost(good, good, 0).item() < cost(bad, bad, 0).item()


def test_the_cost_is_differentiable_in_x_and_y_only():
    cost = tube_cost(Scaler(), THRESHOLD, HEADING)
    x0 = torch.randn(2, 4, 200, requires_grad=True)
    grad, = torch.autograd.grad(cost(x0, x0, 0).sum(), x0)
    assert torch.isfinite(grad).all()
    assert grad[:, :2].abs().sum() > 0, "x and y must receive gradient"
    assert grad[:, 2].abs().sum() == 0, "altitude must not be constrained"
    assert grad[:, 3].abs().sum() == 0, "elapsed time must not be constrained"


def test_the_cost_only_sees_the_final_window():
    cost = tube_cost(Scaler(), THRESHOLD, HEADING, final_window=30)
    x0 = torch.randn(1, 4, 200, requires_grad=True)
    grad, = torch.autograd.grad(cost(x0, x0, 0).sum(), x0)
    assert grad[:, :, :-30].abs().sum() == 0, "earlier samples must stay free"
    assert grad[:, :2, -30:].abs().sum() > 0


def test_the_cost_does_not_constrain_the_endpoint_specifically():
    """The last sample carries no more weight than any other candidate."""
    cost = tube_cost(Scaler(), THRESHOLD, HEADING)
    x0 = torch.randn(1, 4, 200, requires_grad=True)
    grad, = torch.autograd.grad(cost(x0, x0, 0).sum(), x0)
    last = grad[0, :2, -1].abs().sum()
    window = grad[0, :2, -30:].abs().sum()
    assert last < window, "the endpoint is not singled out"


def test_the_cost_draws_no_random_numbers():
    cost = tube_cost(Scaler(), THRESHOLD, HEADING)
    x0 = torch.randn(2, 4, 200)
    before = torch.random.get_rng_state()
    cost(x0, x0, 0)
    assert torch.equal(before, torch.random.get_rng_state())


# ------------------------------------------------------------ matched sampling --
def test_scale_zero_is_bit_identical_to_ordinary_frozen_sampling():
    ddpm = build()
    cost = tube_cost(Scaler(), THRESHOLD, HEADING)
    g1 = torch.Generator().manual_seed(42)
    plain = ddpm.sample(3, (4, 200), device="cpu", generator=g1)
    g2 = torch.Generator().manual_seed(42)
    zero = ddpm.sample(3, (4, 200), device="cpu", generator=g2, grad_fn=cost,
                       grad_scale=0.0)
    assert torch.equal(plain, zero)


def test_every_scale_sees_the_same_noise():
    """Guidance must change the trajectory, not the random stream."""
    ddpm = build()
    cost = tube_cost(Scaler(), THRESHOLD, HEADING)
    out = {}
    for scale in (0.0, 100.0, 800.0):
        g = torch.Generator().manual_seed(7)
        out[scale] = ddpm.sample(2, (4, 200), device="cpu", generator=g,
                                 grad_fn=cost, grad_scale=scale)
    assert not torch.equal(out[0.0], out[100.0])
    assert not torch.equal(out[100.0], out[800.0])
    # repeating a scale reproduces it exactly
    g = torch.Generator().manual_seed(7)
    again = ddpm.sample(2, (4, 200), device="cpu", generator=g, grad_fn=cost,
                        grad_scale=800.0)
    assert torch.equal(out[800.0], again)


def test_a_stronger_scale_moves_further_in_the_same_direction():
    ddpm = build()
    cost = tube_cost(Scaler(), THRESHOLD, HEADING)
    out = {}
    for scale in (0.0, 100.0, 300.0):
        g = torch.Generator().manual_seed(3)
        out[scale] = ddpm.sample(2, (4, 200), device="cpu", generator=g,
                                 grad_fn=cost, grad_scale=scale)
    d1 = (out[100.0] - out[0.0]).flatten()
    d3 = (out[300.0] - out[0.0]).flatten()
    assert d3.norm() > d1.norm()
    assert torch.dot(d1, d3) > 0


def test_the_frozen_model_is_unchanged_by_guidance():
    ddpm = build()
    before = {k: v.clone() for k, v in ddpm.state_dict().items()}
    cost = tube_cost(Scaler(), THRESHOLD, HEADING)
    g = torch.Generator().manual_seed(1)
    ddpm.sample(2, (4, 200), device="cpu", generator=g, grad_fn=cost,
                grad_scale=300.0)
    for k, v in ddpm.state_dict().items():
        assert torch.equal(before[k], v), f"{k} changed"
    assert all(p.grad is None for p in ddpm.parameters())


def test_crossing_score_uses_rectangles_not_loss_circles():
    # 100 m cross-track is inside the loss circle but outside the scored gate.
    x = straight_through(cross_m=100.)
    assert not passage(x, THRESHOLD, HEADING)["ordered"][0]


def test_cost_gate_windows_are_first_24_and_last_24_of_final_30():
    from model.tube import FINAL_WINDOW, GATE_SEPARATION, N_NEAREST
    assert (FINAL_WINDOW, GATE_SEPARATION, N_NEAREST) == (30, 6, 3)
    ids = np.arange(1, 31)
    assert ids[:-GATE_SEPARATION].tolist() == list(range(1, 25))
    assert ids[GATE_SEPARATION:].tolist() == list(range(7, 31))


def test_fixed_runway_samples_reproduce_compliance_and_assignments():
    from model import config as C
    from model.runway_metrics import assign_runways, counts
    root = Path(__file__).resolve().parents[1]
    cfg, _ = C.load(root=root)
    if not (root / "reference/runway/scale_0.npz").exists():
        pytest.skip("reference data not downloaded")
    C.verify_reference(cfg, root)
    geometry = json.loads((root / cfg["runway"]["geometry"]).read_text())["runways"]
    expected = json.loads((root / cfg["runway"]["paper_results"]).read_text())
    target = geometry["18C"]
    for row in expected["conditions"]:
        x = np.load(root / f"reference/runway/scale_{row['scale']:g}.npz")["X"].astype(np.float64)
        p = passage(x, target["threshold_xy_m"], target["heading_deg"])
        assert len(x) == row["n"]
        assert p["ordered"].mean() == row["ordered_passage"]
        assert p["endpoint_in_region"].mean() == row["endpoint_compliance"]
        assert counts(assign_runways(x, geometry)) == row["runway_assignment"]
