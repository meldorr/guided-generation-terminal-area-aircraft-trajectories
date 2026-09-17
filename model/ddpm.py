"""The unconditional DDPM: forward noising, training loss and reverse sampling.

The paper configuration: 1000 linear diffusion steps from beta 1e-4 to 2e-2,
epsilon prediction, posterior reverse variance, EMA weights for sampling and no
classifier-free branch. The same posterior variance scales the guidance
gradients used by the holding and runway stages.

DETERMINISM
-----------
Every stochastic operation takes an explicit ``torch.Generator``. Sampling with
the same generator seed gives the same trajectories, which is what makes a
generated set reproducible from its recorded substream rather than from luck.

GUIDANCE HOOKS ARE PRESENT BUT INERT
------------------------------------
``sample`` accepts ``grad_fn`` and ``hard_fn`` and does nothing with them unless
they are supplied. They are here so the guidance stages extend this sampler
instead of rewriting it, and a test asserts that guidance at scale zero is
bit-identical to ordinary sampling.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

SIGMA_KINDS = ("beta", "posterior")


class ForwardSchedule:
    """The forward noising schedule alone: no denoiser, no trained weights.

    Classifier training needs only ``q(x_t | x_0)``, which is a function of the
    beta schedule and nothing else. Loading a 268 MB DDPM checkpoint to read
    six numbers would also make the classifier stage depend on unconditional
    training having finished, which it does not: the two can be trained in
    either order, or at the same time.
    """

    def __init__(self, timesteps: int = 1000, beta_start: float = 1e-4,
                 beta_end: float = 2e-2):
        self.timesteps = int(timesteps)
        self.betas = torch.linspace(beta_start, beta_end, self.timesteps)
        self.alphas = 1.0 - self.betas
        self.abar = torch.cumprod(self.alphas, dim=0)

    @classmethod
    def from_config(cls, cfg: dict) -> "ForwardSchedule":
        d = cfg["diffusion"]
        return cls(d["timesteps"], d["beta_start"], d["beta_end"])

    def to(self, device) -> "ForwardSchedule":
        self.betas = self.betas.to(device)
        self.alphas = self.alphas.to(device)
        self.abar = self.abar.to(device)
        return self

    def noised(self, x0: torch.Tensor, t: torch.Tensor,
               noise: torch.Tensor) -> torch.Tensor:
        """``sqrt(abar) x0 + sqrt(1 - abar) noise``, with supplied noise."""
        ab = self.abar.to(x0.device).gather(0, t).view(-1, *([1] * (x0.dim() - 1)))
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise


class DDPM(nn.Module):
    """Gaussian diffusion over (B, C, T) trajectories, epsilon parameterised."""

    def __init__(self, model: nn.Module, timesteps: int = 1000,
                 beta_start: float = 1e-4, beta_end: float = 2e-2,
                 clamp: float = 10.0, sigma_kind: str = "posterior"):
        super().__init__()
        if sigma_kind not in SIGMA_KINDS:
            raise ValueError(f"sigma_kind must be one of {SIGMA_KINDS}")
        self.model = model
        self.timesteps = int(timesteps)
        self.clamp = float(clamp)
        self.sigma_kind = sigma_kind

        betas = torch.linspace(beta_start, beta_end, self.timesteps)
        alphas = 1.0 - betas
        abar = torch.cumprod(alphas, dim=0)
        abar_prev = torch.cat([torch.ones(1), abar[:-1]])

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("abar", abar)
        self.register_buffer("abar_prev", abar_prev)
        # Used by the guidance stages to scale the gradient on the reverse mean.
        self.register_buffer("posterior_variance",
                             betas * (1.0 - abar_prev) / (1.0 - abar))

    # ------------------------------------------------------------ helpers --
    def _gather(self, buf: torch.Tensor, t: torch.Tensor,
                x: torch.Tensor) -> torch.Tensor:
        return buf.gather(0, t).view(-1, *([1] * (x.dim() - 1)))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor,
                 noise: torch.Tensor | None = None,
                 generator: torch.Generator | None = None):
        """Forward diffusion: return ``(x_t, noise)``."""
        if noise is None:
            noise = torch.randn(x0.shape, generator=generator,
                                device=x0.device, dtype=x0.dtype)
        ab = self._gather(self.abar, t, x0)
        return ab.sqrt() * x0 + (1.0 - ab).sqrt() * noise, noise

    def predict_x0(self, x_t: torch.Tensor, t: torch.Tensor,
                   eps: torch.Tensor) -> torch.Tensor:
        """The clean-trajectory estimate the runway guidance acts on."""
        ab = self._gather(self.abar, t, x_t)
        return (x_t - (1.0 - ab).sqrt() * eps) / ab.sqrt()

    # ------------------------------------------------------------ training --
    def loss(self, x0: torch.Tensor, generator: torch.Generator | None = None,
             t: torch.Tensor | None = None,
             noise: torch.Tensor | None = None) -> torch.Tensor:
        """Noise-prediction MSE at uniformly sampled diffusion steps.

        ``t`` and ``noise`` may be supplied instead of drawn. Gradient
        accumulation uses that to draw once for the whole effective batch and
        hand each micro-batch its own slice, so splitting a batch for memory
        does not change which noise the optimiser sees.
        """
        b = x0.shape[0]
        if t is None:
            t = torch.randint(0, self.timesteps, (b,), generator=generator,
                              device=x0.device)
        x_t, noise = self.q_sample(x0, t, noise=noise, generator=generator)
        return F.mse_loss(self.model(x_t, t), noise)

    def forward(self, x0: torch.Tensor, **kw) -> torch.Tensor:
        return self.loss(x0, **kw)

    # ------------------------------------------------------------ sampling --
    def sigma(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        buf = self.betas if self.sigma_kind == "beta" else self.posterior_variance
        return self._gather(buf, t, x).sqrt()

    @torch.no_grad()
    def sample(self, n: int, shape: tuple[int, int], device="cpu",
               generator: torch.Generator | None = None,
               grad_fn: Callable | None = None, grad_scale: float = 0.0,
               hard_fn: Callable | None = None,
               progress: Callable | None = None) -> torch.Tensor:
        """Reverse diffusion from noise to ``(n, C, T)``.

        ``grad_fn`` and ``hard_fn`` are the guidance hooks and are inert here:
        with the defaults this is the plain unconditional sampler.
        """
        x = torch.randn((n, *shape), generator=generator, device=device)
        guided = grad_fn is not None and grad_scale != 0.0

        for i in reversed(range(self.timesteps)):
            t = torch.full((n,), i, device=device, dtype=torch.long)
            ab = self._gather(self.abar, t, x)
            beta = self._gather(self.betas, t, x)
            alpha = self._gather(self.alphas, t, x)

            if guided:
                with torch.enable_grad():
                    xg = x.detach().requires_grad_(True)
                    eps_g = self.model(xg, t)
                    x0 = self.predict_x0(xg, t, eps_g)
                    cost = grad_scale * grad_fn(x0, xg, i).sum()
                    grad = torch.autograd.grad(cost, xg)[0]
                eps = eps_g.detach()
            else:
                eps = self.model(x, t)
                grad = None

            mean = (x - beta / (1.0 - ab).sqrt() * eps) / alpha.sqrt()
            if grad is not None:
                # variance-annealed, as the reference guidance does
                mean = mean - self._gather(self.posterior_variance, t, x) * grad

            if i == 0:
                x = mean
            else:
                noise = torch.randn(x.shape, generator=generator, device=device)
                x = mean + self.sigma(t, x) * noise
            x = x.clamp(-self.clamp, self.clamp)

            if hard_fn is not None:
                x = hard_fn(x, i)
            if progress is not None:
                progress(i)
        return x

    def config(self) -> dict:
        """Everything a checkpoint needs to rebuild this schedule."""
        return {"timesteps": self.timesteps,
                "beta_start": float(self.betas[0]),
                "beta_end": float(self.betas[-1]),
                "clamp": self.clamp,
                "sigma_kind": self.sigma_kind,
                "parameterisation": "epsilon"}


class EMA:
    """Exponential moving average of the weights, used for sampling.

    The averaged weights are what every reported result was sampled from, and
    what the guidance stages freeze, so the EMA state is part of the
    checkpoint rather than a training convenience discarded at the end.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        if not 0.0 < decay < 1.0:
            raise ValueError(f"decay must be in (0, 1), got {decay}")
        self.decay = float(decay)
        self.shadow = {k: v.detach().clone()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(self.decay).add_(v.detach(),
                                                     alpha=1.0 - self.decay)
            else:
                self.shadow[k].copy_(v)

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow)
