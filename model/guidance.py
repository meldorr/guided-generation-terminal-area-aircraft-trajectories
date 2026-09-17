"""Classifier guidance on a frozen DDPM.

The reverse mean is shifted along the classifier's gradient with respect to
the *noised* state:

    mean_guided = mean + scale * posterior_variance * grad_x log p(y | x_t, t)

WHY A SEPARATE SAMPLER RATHER THAN THE DDPM's OWN HOOK
-------------------------------------------------------
``DDPM.sample`` carries a ``grad_fn`` hook, but it evaluates the denoiser under
``enable_grad`` so a cost can be written against the clean estimate. Classifier
guidance needs no such thing: the gradient flows through the classifier alone,
and building a graph through 16.7 M denoiser parameters at each of 1000 steps
would roughly double the cost and the memory for nothing.

So this reimplements the reverse loop, and draws from the generator in exactly
the same order, which is what makes ``scale=0`` reproduce ordinary sampling bit
for bit from the same seed. That is the property the sweep rests on: the
guided and unguided arms differ by the guidance term and by nothing else.

The frozen DDPM is never modified: it is loaded, set to eval, and read.
"""
from __future__ import annotations

from typing import Callable

import torch

from .classifier import HOLDING_CLASS


def classifier_grad_fn(classifier: torch.nn.Module,
                       cls: int = HOLDING_CLASS) -> Callable:
    """A ``(x_t, t) -> grad_x log p(cls | x_t, t)`` closure.

    The classifier stays in eval mode and its parameters are never updated;
    only the gradient with respect to the input is taken.
    """
    classifier.eval()

    def grad_fn(x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            xg = x_t.detach().requires_grad_(True)
            logp = classifier.log_prob(xg, t, cls).sum()
            grad, = torch.autograd.grad(logp, xg)
        return grad.detach()

    return grad_fn


@torch.no_grad()
def guided_sample(ddpm, n: int, shape: tuple[int, int], device="cpu",
                  generator: torch.Generator | None = None,
                  grad_fn: Callable | None = None, scale: float = 0.0,
                  progress: Callable | None = None) -> torch.Tensor:
    """Reverse diffusion with an optional classifier-guidance term."""
    guided = grad_fn is not None and scale != 0.0
    x = torch.randn((n, *shape), generator=generator, device=device)

    for i in reversed(range(ddpm.timesteps)):
        t = torch.full((n,), i, device=device, dtype=torch.long)
        ab = ddpm._gather(ddpm.abar, t, x)
        beta = ddpm._gather(ddpm.betas, t, x)
        alpha = ddpm._gather(ddpm.alphas, t, x)

        eps = ddpm.model(x, t)
        mean = (x - beta / (1.0 - ab).sqrt() * eps) / alpha.sqrt()

        if guided:
            grad = grad_fn(x, t)
            var = ddpm._gather(ddpm.posterior_variance, t, x)
            mean = mean + scale * var * grad

        if i == 0:
            x = mean
        else:
            noise = torch.randn(x.shape, generator=generator, device=device)
            x = mean + ddpm.sigma(t, x) * noise
        x = x.clamp(-ddpm.clamp, ddpm.clamp)

        if progress is not None:
            progress(i)
    return x
