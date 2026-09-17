"""The training step: learning rate, and one effective batch at a time.

The original training drops the last incomplete batch, so an epoch is
``len(train) // 128`` steps -- 215 at EHAM, 87 at LSZH. Keeping a short final
batch would add a step per epoch and shift the whole learning-rate schedule,
which is a change to the optimisation and nothing to do with which GPU ran it.

MICRO-BATCHING IS A MEMORY ADAPTATION, NOT A SCIENTIFIC ONE
-----------------------------------------------------------
When a GPU cannot hold 128 trajectories, the effective batch is split. Two
things make the split exact rather than approximate:

* the timesteps and the noise are drawn **once for the whole effective batch**
  and handed to each micro-batch as a slice, so the optimiser sees the same
  random draw either way;
* each micro-batch's mean loss is weighted by its share of the effective
  batch. Weighting every micro-batch by ``1/n_micro`` instead is wrong as soon
  as one of them is short: a final micro-batch of 16 out of 128 would
  contribute a quarter of its mean loss rather than an eighth of the batch.

With those two, the split computes the same loss and the same gradient. It is
still floating-point arithmetic in a different order, so the results agree to
numerical tolerance rather than bit for bit, which is how the tests compare
them.
"""
from __future__ import annotations

import os
from pathlib import Path

import torch


def lr_at(step: int, total: int, cfg: dict) -> float:
    """Linear warmup to the peak, then linear decay to the floor."""
    warmup = max(1, int(round(cfg["warmup_fraction"] * total)))
    if step < warmup:
        return cfg["lr_start"] + (cfg["lr_peak"] - cfg["lr_start"]) * (step / warmup)
    frac = min((step - warmup) / max(1, total - warmup), 1.0)
    return cfg["lr_peak"] + (cfg["lr_end"] - cfg["lr_peak"]) * frac


def steps_per_epoch(n_train: int, batch_size: int) -> int:
    """Full batches only. The short final batch is dropped, as in the original."""
    return n_train // batch_size


def backward_effective_batch(ddpm, xb: torch.Tensor, micro_batch: int | None,
                             generator: torch.Generator | None = None,
                             t: torch.Tensor | None = None,
                             noise: torch.Tensor | None = None) -> float:
    """Accumulate gradients over one effective batch. Returns its mean loss.

    Caller zeroes the gradients before and clips, steps and updates the EMA
    after: those happen once per effective batch, never once per micro-batch.
    """
    n = int(xb.shape[0])
    if t is None:
        t = torch.randint(0, ddpm.timesteps, (n,), generator=generator,
                          device=xb.device)
    if noise is None:
        noise = torch.randn(xb.shape, generator=generator, device=xb.device,
                            dtype=xb.dtype)

    size = n if not micro_batch else min(int(micro_batch), n)
    total = 0.0
    for start in range(0, n, size):
        stop = min(start + size, n)
        share = (stop - start) / n
        part = ddpm.loss(xb[start:stop], t=t[start:stop],
                         noise=noise[start:stop])
        (part * share).backward()
        total += float(part.detach()) * share
    return total


# ------------------------------------------------------------ resume ------
#: Settings that define the optimisation. A resume that changed any of these
#: would silently continue a different experiment from the one interrupted, so
#: they are stored with the checkpoint and compared when it is loaded.
RESUME_SETTINGS = ("seed", "airport", "epochs", "batch_size", "steps_per_epoch",
                   "total_steps", "lr_start", "lr_peak", "lr_end",
                   "warmup_fraction", "weight_decay", "gradient_clip_norm")


def resume_settings(cfg: dict, airport: str, epochs: int, per_epoch: int) -> dict:
    t = cfg["training"]
    return {"seed": cfg["seed"], "airport": airport, "epochs": int(epochs),
            "batch_size": int(t["batch_size"]), "steps_per_epoch": int(per_epoch),
            "total_steps": int(per_epoch * epochs),
            "lr_start": float(t["lr_start"]), "lr_peak": float(t["lr_peak"]),
            "lr_end": float(t["lr_end"]),
            "warmup_fraction": float(t["warmup_fraction"]),
            "weight_decay": float(t["weight_decay"]),
            "gradient_clip_norm": float(t["gradient_clip_norm"])}


def save_resume(payload: dict, dest) -> None:
    """Write a recovery checkpoint through a temporary file, then replace.

    An interruption during ``torch.save`` leaves a half-written file. If that
    file is the previous checkpoint, the interruption has destroyed the only
    thing that could have recovered from it. So the new one is written beside
    it, reopened to prove it is readable, and only then moved into place --
    ``os.replace`` is atomic within a directory, so the old checkpoint survives
    until the new one is complete.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp)
        torch.load(tmp, map_location="cpu", weights_only=False)
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def load_resume(path, expected: dict, device="cpu") -> dict:
    """Load a recovery checkpoint, refusing one from a different experiment."""
    ck = torch.load(path, map_location=device, weights_only=False)
    stored = ck.get("settings")
    if stored is None:
        raise SystemExit(
            f"{path} carries no training settings; it predates this check and "
            "cannot be verified. Start a new run rather than resuming blind.")
    # Only what the caller declares is compared, so a narrower check is
    # possible; the training script always passes the full set.
    differs = {k: (stored.get(k), expected[k]) for k in RESUME_SETTINGS
               if k in expected and stored.get(k) != expected[k]}
    if differs:
        lines = "\n".join(f"    {k}: checkpoint {a!r}, now {b!r}"
                           for k, (a, b) in differs.items())
        raise SystemExit(
            f"{path} was written under different settings:\n{lines}\n"
            "  Resuming would continue a different experiment. Use a new run "
            "name, or restore the original settings.")
    return ck
