"""Essential checks on the shared model code.

    pytest tests/test_model.py -q

Small and fast: the architecture is the paper's, the diffusion schedule is the
paper's, sampling is deterministic given its generator, and the guidance hooks
are inert when unused. The last one matters because the holding and runway
stages add guidance to this same sampler; if scale zero were not ordinary
sampling, every guided result would be measured against a moved baseline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from model import config as C                                       # noqa: E402
from model.ddpm import DDPM, EMA                                    # noqa: E402
from model.tcn import UnconditionalTCN                              # noqa: E402

CFG, MACHINE = C.load(root=ROOT)


@pytest.fixture(scope="module")
def net():
    m = {k: CFG["model"][k] for k in
         ("in_channels", "t_len", "base_channels", "channel_mults",
          "kernel_size", "dilations_per_level", "time_dim", "dropout")}
    m["channel_mults"] = tuple(m["channel_mults"])
    m["dilations_per_level"] = tuple(m["dilations_per_level"])
    return UnconditionalTCN(**m)


def tiny():
    """A small denoiser, so the sampling checks run in seconds."""
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv1d(4, 4, 3, padding=1)

        def forward(self, x, t):
            return self.conv(x) * (1.0 + 0.001 * t.float()[:, None, None])

    torch.manual_seed(0)
    return DDPM(Tiny(), timesteps=12)


# ------------------------------------------------------------ architecture --
def test_parameter_count_is_the_paper_model(net):
    assert net.n_parameters() == CFG["model"]["parameters"] == 16_729_028


def test_state_dictionary_matches_the_reference_checkpoints(net):
    assert len(net.state_dict()) == 274


def test_the_prior_has_no_label_input(net):
    """A label must have no path into the network, not merely go unused."""
    names = " ".join(n.lower() for n in dict(net.named_parameters()))
    for forbidden in ("class", "label", "cond", "runway", "flow", "holding"):
        assert forbidden not in names


def test_forward_shape_and_timestep_contract(net):
    x = torch.randn(2, 4, 200)
    t = torch.randint(0, 1000, (2,))
    assert net(x, t).shape == x.shape
    with pytest.raises(ValueError):
        net(x, torch.randint(0, 1000, (3,)))       # wrong batch of timesteps


# --------------------------------------------------------------- schedule --
def test_diffusion_schedule_is_the_paper_schedule():
    d = CFG["diffusion"]
    ddpm = DDPM(torch.nn.Identity(), timesteps=d["timesteps"],
                beta_start=d["beta_start"], beta_end=d["beta_end"],
                clamp=d["clamp"], sigma_kind=d["sigma_kind"])
    assert ddpm.timesteps == 1000
    assert float(ddpm.betas[0]) == pytest.approx(1e-4)
    assert float(ddpm.betas[-1]) == pytest.approx(2e-2)
    assert torch.all(ddpm.betas.diff() > 0), "the schedule should be linear"
    assert ddpm.config()["parameterisation"] == "epsilon"


def test_posterior_variance_is_used_for_the_reverse_noise():
    ddpm = tiny()
    t = torch.tensor([5])
    x = torch.zeros(1, 4, 8)
    expected = ddpm.posterior_variance[5].sqrt()
    assert torch.allclose(ddpm.sigma(t, x).squeeze(), expected)


def test_forward_noising_recovers_the_clean_estimate():
    ddpm = tiny()
    x0 = torch.randn(3, 4, 16)
    t = torch.full((3,), 7, dtype=torch.long)
    xt, noise = ddpm.q_sample(x0, t, generator=torch.Generator().manual_seed(1))
    assert torch.allclose(ddpm.predict_x0(xt, t, noise), x0, atol=1e-5)


# ---------------------------------------------------------------- sampling --
def test_sampling_is_reproducible_from_its_generator():
    ddpm = tiny()
    a = ddpm.sample(2, (4, 16), generator=torch.Generator().manual_seed(42))
    b = ddpm.sample(2, (4, 16), generator=torch.Generator().manual_seed(42))
    assert torch.equal(a, b)


def test_a_different_stream_gives_different_samples():
    ddpm = tiny()
    a = ddpm.sample(2, (4, 16), generator=torch.Generator().manual_seed(1))
    b = ddpm.sample(2, (4, 16), generator=torch.Generator().manual_seed(2))
    assert not torch.equal(a, b)


def test_guidance_at_scale_zero_is_ordinary_sampling():
    """The baseline the guidance stages are measured against."""
    ddpm = tiny()

    def cost(x0, xt, i):
        return (x0 ** 2).sum(dim=(1, 2))

    plain = ddpm.sample(3, (4, 16), generator=torch.Generator().manual_seed(7))
    zero = ddpm.sample(3, (4, 16), generator=torch.Generator().manual_seed(7),
                       grad_fn=cost, grad_scale=0.0)
    assert torch.equal(plain, zero)


def test_sampling_leaves_the_weights_untouched():
    ddpm = tiny()
    before = {k: v.clone() for k, v in ddpm.state_dict().items()}
    ddpm.sample(2, (4, 16), generator=torch.Generator().manual_seed(3))
    for k, v in ddpm.state_dict().items():
        assert torch.equal(before[k], v)
    assert all(p.grad is None for p in ddpm.parameters())


# --------------------------------------------------------------------- EMA --
def test_ema_tracks_the_weights_without_replacing_them():
    torch.manual_seed(0)
    m = torch.nn.Conv1d(4, 4, 3)
    ema = EMA(m, decay=0.9)
    start = ema.shadow["weight"].clone()
    with torch.no_grad():
        m.weight.add_(1.0)
    ema.update(m)
    moved = ema.shadow["weight"]
    assert not torch.equal(moved, start)
    assert not torch.equal(moved, m.weight)        # averaged, not copied
    assert torch.allclose(moved, 0.9 * start + 0.1 * m.weight)


def test_ema_rejects_a_degenerate_decay():
    m = torch.nn.Conv1d(4, 4, 3)
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            EMA(m, decay=bad)


# --------------------------------------------------------------- reference --
@pytest.mark.parametrize("airport", CFG["airports"])
def test_reference_checkpoint_matches_the_configured_architecture(airport):
    path = ROOT / CFG["reference"]["root"] / \
        CFG["reference"]["checkpoint"].format(airport=airport)
    if not path.is_file():
        pytest.skip(f"{path.name} not present")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    assert ck["parameters"] == CFG["model"]["parameters"]
    assert ck["state_tensors"] == 274
    assert ck["seed"] == CFG["seed"]
    assert set(ck["ema"]) == set(ck["model"]), "EMA and raw weights disagree"
    for key in ("timesteps", "beta_start", "beta_end", "sigma_kind"):
        expected = CFG["diffusion"][key]
        got = ck["ddpm_config"][key]
        assert got == pytest.approx(expected) if isinstance(got, float) \
            else got == expected


@pytest.mark.parametrize("airport", CFG["airports"])
def test_reference_samples_have_the_expected_shape(airport):
    path = ROOT / CFG["reference"]["root"] / \
        CFG["reference"]["samples"].format(airport=airport)
    if not path.is_file():
        pytest.skip(f"{path.name} not present")
    X = np.load(path)["X"]
    assert X.ndim == 3 and X.shape[1:] == (200, 4)
    assert np.isfinite(X).all()
