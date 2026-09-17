"""Named deterministic substreams.

The seed is never used directly. Each consumer asks for a named substream, and
the name is folded with the seed through BLAKE2b into an independent
generator. Two components can then never silently consume each other's random
numbers, and a result can be regenerated from its recorded stream name without
knowing the order the code happened to run in.

BLAKE2b rather than Python's ``hash()``, which is salted per process.
"""
from __future__ import annotations

import hashlib

import numpy as np


def _digest(seed: int, name: str) -> int:
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")
    if not name:
        raise ValueError("substream name must be a non-empty string")
    payload = f"guided-generation|seed={int(seed)}|stream={name}".encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=16).digest(), "big")


def substream(seed: int, name: str) -> np.random.Generator:
    """The independent numpy generator for ``name`` under ``seed``."""
    return np.random.default_rng(_digest(seed, name))


def torch_generator(seed: int, name: str, device: str = "cpu"):
    """The same stream as a seeded ``torch.Generator``.

    Imported lazily so that evaluation runs without torch installed.
    """
    import torch

    g = torch.Generator(device=device)
    g.manual_seed(_digest(seed, name) % (2**63 - 1))
    return g
