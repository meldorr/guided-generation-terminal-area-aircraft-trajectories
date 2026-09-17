#!/usr/bin/env python3
"""Train one unconditional DDPM per airport.

    python stages/1_unconditional/train.py --airport eham --name rtx3070-run
    python stages/1_unconditional/train.py --airport eham --name my-run --resume
    python stages/1_unconditional/train.py --airport lszh --name smoke --epochs 2

The prior sees only the noised trajectory and the diffusion step. Runway, flow
and holding labels have no input path, which is what makes the guidance stages
a test of control rather than of memorised conditioning.

Every stochastic choice comes from a named substream under the paper seed:
weight initialisation, batch order per epoch, and the training noise. Nothing
falls back to global random state.

An epoch is ``len(train) // 128`` steps: the short final batch is dropped, as
in the original run, so the learning-rate schedule lines up. If a GPU cannot
hold 128 trajectories, set ``training.micro_batch`` in configs/machine.yaml;
the effective batch, its noise and its weighting are unchanged, so the split
computes the same loss and gradient -- to numerical tolerance, since the
arithmetic happens in a different order, not bit for bit.

A periodic resume checkpoint is written every ``checkpoint_every_epochs``,
through a temporary file and an atomic replace so an interruption cannot
destroy the previous one. It carries the optimiser, EMA, step counter, both
random generator states and the training settings, and a resume that would
continue under different settings is refused. If a resume checkpoint is
present, this refuses to start over in place: pass ``--resume`` or choose a
new run name.

A fresh run is not expected to reproduce the paper's weights. Training is not
bit-reproducible across GPUs and small differences compound over 2000 epochs.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np                                                  # noqa: E402
import torch                                                        # noqa: E402
from torch.utils.data import DataLoader, TensorDataset              # noqa: E402

from model import config as C                                       # noqa: E402
from model.data import load, to_model_space                         # noqa: E402
from model.ddpm import DDPM, EMA                                    # noqa: E402
from model.seeding import torch_generator                           # noqa: E402
from model.tcn import UnconditionalTCN                              # noqa: E402
from model.training import (backward_effective_batch, load_resume,  # noqa: E402
                            lr_at, resume_settings, save_resume,
                            steps_per_epoch)


def build(cfg: dict, airport: str, device: str):
    torch.manual_seed(torch_generator(
        cfg["seed"],
        cfg["substreams"]["model_init"].format(airport=airport)).initial_seed())
    mc = {k: cfg["model"][k] for k in
          ("in_channels", "t_len", "base_channels", "channel_mults",
           "kernel_size", "dilations_per_level", "time_dim", "dropout")}
    mc["channel_mults"] = tuple(mc["channel_mults"])
    mc["dilations_per_level"] = tuple(mc["dilations_per_level"])
    net = UnconditionalTCN(**mc).to(device)
    if net.n_parameters() != cfg["model"]["parameters"]:
        raise SystemExit(f"model has {net.n_parameters():,} parameters, the "
                         f"configuration expects {cfg['model']['parameters']:,}")
    d = cfg["diffusion"]
    ddpm = DDPM(net, timesteps=d["timesteps"], beta_start=d["beta_start"],
                beta_end=d["beta_end"], clamp=d["clamp"],
                sigma_kind=d["sigma_kind"]).to(device)
    ema = EMA(net, decay=d["ema_decay"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["training"]["lr_start"],
                            weight_decay=cfg["training"]["weight_decay"])
    return net, ddpm, ema, opt, mc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--airport", required=True, choices=("eham", "lszh"))
    ap.add_argument("--name", required=True, help="run directory name")
    ap.add_argument("--epochs", type=int, default=None,
                    help="override the paper's epoch count (smoke runs only)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from this run's resume checkpoint if present")
    ap.add_argument("--stop-after-epoch", type=int, default=None,
                    help="exit cleanly after this epoch, leaving a resume "
                         "checkpoint; stands in for a job killed at the wall "
                         "clock so the resume path can be tested")
    a = ap.parse_args()

    cfg, machine = C.load()
    device = C.device_for(machine)
    airport, seed = a.airport, cfg["seed"]
    t_cfg = cfg["training"]
    epochs = a.epochs if a.epochs is not None else t_cfg["epochs"]
    is_smoke = a.epochs is not None

    out = C.stage_dir(cfg, a.name, ROOT)
    final_path = out / f"ddpm_{airport}.pt"
    resume_path = out / f"ddpm_{airport}_resume.pt"
    if final_path.exists():
        raise SystemExit(f"{final_path} exists; refusing to overwrite a trained "
                         "model. Use a different --name.")
    if resume_path.exists() and not a.resume:
        raise SystemExit(
            f"{resume_path} exists: this run was interrupted. Pass --resume to "
            "continue it, or use a different --name. Starting over in place "
            "would overwrite the checkpoint that could recover it.")

    d = load(cfg, airport, ROOT, parts=("train", "val"))   # test never opened
    Xtr = torch.from_numpy(to_model_space(d["parts"]["train"], d["scaler"]))
    Xva = torch.from_numpy(to_model_space(d["parts"]["val"], d["scaler"]))

    batch = int(t_cfg["batch_size"])
    micro = machine["training"].get("micro_batch")
    per_epoch = steps_per_epoch(len(Xtr), batch)
    total_steps = per_epoch * epochs

    net, ddpm, ema, opt, mc = build(cfg, airport, device)
    noise_gen = torch_generator(
        seed, cfg["substreams"]["train_noise"].format(airport=airport),
        device=device)

    settings = resume_settings(cfg, airport, epochs, per_epoch)
    start_epoch, global_step, history = 0, 0, []
    if a.resume and resume_path.exists():
        ck = load_resume(resume_path, settings, device)
        net.load_state_dict(ck["model"])
        ema.shadow = {k: v.to(device) for k, v in ck["ema"].items()}
        opt.load_state_dict(ck["optimizer"])
        start_epoch, global_step = ck["epoch"] + 1, ck["global_step"]
        history = ck.get("history", [])
        # torch.load moved every tensor to the device; a generator state has
        # to go back as a CPU ByteTensor
        noise_gen.set_state(ck["noise_generator_state"].cpu().to(torch.uint8))
        torch.set_rng_state(ck["torch_rng_state"].cpu().to(torch.uint8))
        print(f"  resumed from epoch {ck['epoch']}, step {global_step}")
    elif a.resume:
        print(f"  no resume checkpoint at {resume_path.name}; starting fresh")

    print(f"  {airport.upper()}  {net.n_parameters():,} parameters  device {device}")
    print(f"  {len(Xtr):,} training flights, batch {batch}"
          + (f" in micro-batches of {micro}" if micro else "")
          + f", {per_epoch} steps/epoch x {epochs} epochs = {total_steps:,} steps")
    print(f"  the short final batch of each epoch is dropped, as in the original")
    if is_smoke:
        print("  SMOKE RUN: the epoch count is overridden; not a paper model")

    save_every = int(machine["training"]["checkpoint_every_epochs"])
    log_every = int(machine["training"]["log_every_epochs"])
    t0 = time.time()

    for epoch in range(start_epoch, epochs):
        net.train()
        loader = DataLoader(
            TensorDataset(Xtr), batch_size=batch, shuffle=True, drop_last=True,
            generator=torch_generator(
                seed, cfg["substreams"]["dataloader"].format(airport=airport,
                                                             epoch=epoch)),
            num_workers=int(machine["dataloader_workers"]))
        losses = []
        for (xb,) in loader:
            for group in opt.param_groups:
                group["lr"] = lr_at(global_step, total_steps, t_cfg)
            opt.zero_grad(set_to_none=True)
            losses.append(backward_effective_batch(
                ddpm, xb.to(device), micro, generator=noise_gen))
            torch.nn.utils.clip_grad_norm_(net.parameters(),
                                           t_cfg["gradient_clip_norm"])
            opt.step()
            ema.update(net)
            global_step += 1

        entry = {"epoch": epoch, "train_loss": float(np.mean(losses)),
                 "lr": lr_at(global_step, total_steps, t_cfg),
                 "step": global_step, "seconds": round(time.time() - t0, 1)}
        history.append(entry)
        if epoch % log_every == 0 or epoch == epochs - 1:
            print(f"    epoch {epoch:>5}/{epochs}  loss {entry['train_loss']:.5f}"
                  f"  lr {entry['lr']:.2e}  {entry['seconds']:.0f}s", flush=True)

        due = save_every and (epoch + 1) % save_every == 0 and epoch != epochs - 1
        if due or epoch == a.stop_after_epoch:
            save_resume({
                "model": net.state_dict(), "ema": ema.state_dict(),
                "optimizer": opt.state_dict(), "epoch": epoch,
                "global_step": global_step,
                "noise_generator_state": noise_gen.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "history": history, "settings": settings,
                "model_config": mc, "ddpm_config": ddpm.config(),
                "kind": "resume",
            }, resume_path)
            print(f"    wrote {resume_path.name} at epoch {epoch}", flush=True)
            if epoch == a.stop_after_epoch:
                print("  stopping early as requested; resume with --resume")
                return 0

    # validation loss is a monitor, never a selector: the reported model is the
    # last checkpoint's EMA weights
    net.eval()
    with torch.no_grad():
        val_gen = torch_generator(seed, f"validation_noise/{airport}",
                                  device=device)
        val_loss = float(np.mean([
            ddpm.loss(Xva[i:i + batch].to(device), generator=val_gen).item()
            for i in range(0, len(Xva), batch)]))

    torch.save({
        "model": net.state_dict(), "ema": ema.state_dict(),
        "optimizer": opt.state_dict(),
        "model_config": mc, "ddpm_config": ddpm.config(),
        "training_config": t_cfg, "epochs_completed": epochs,
        "steps_per_epoch": per_epoch, "global_step": global_step,
        "seed": seed, "airport": airport,
        "parameters": net.n_parameters(), "state_tensors": len(net.state_dict()),
        "history": history, "val_loss": val_loss,
        "kind": "smoke" if is_smoke else "final",
        "is_the_paper_model": False, "settings": settings,
        "substreams": {k: v.format(airport=airport, epoch="<n>")
                       for k, v in cfg["substreams"].items()},
        "software": {"python": platform.python_version(),
                     "torch": torch.__version__, "numpy": np.__version__,
                     "device": device, "platform": platform.platform()},
        "wall_seconds": round(time.time() - t0, 1),
    }, final_path)
    (out / f"train_{airport}.json").write_text(json.dumps({
        "airport": airport, "seed": seed, "epochs": epochs,
        "steps_per_epoch": per_epoch, "total_steps": total_steps,
        "batch_size": batch, "micro_batch": micro,
        "drop_last": True,
        "kind": "smoke" if is_smoke else "final",
        "is_the_paper_model": False,
        "note": ("training is not bit-reproducible across GPUs; a fresh model "
                 "is a new experiment, reported separately from the paper"),
        "val_loss": val_loss, "history": history,
        "checkpoint": {"path": final_path.name, "sha256": C.sha256(final_path)},
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    print(f"\n  validation loss {val_loss:.5f}")
    print(f"  wrote {final_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
