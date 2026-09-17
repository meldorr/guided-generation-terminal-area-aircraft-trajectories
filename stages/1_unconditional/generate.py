#!/usr/bin/env python3
"""Sample trajectories from a trained unconditional DDPM.

    python stages/1_unconditional/generate.py --airport eham --reference
    python stages/1_unconditional/generate.py --airport eham --run my-run

Sampling uses the **EMA** weights through the full reverse process, with the
sample count and the random substream both fixed in advance: as many samples
as the validation split has flights, drawn from ``generate/{airport}/val``
under the paper seed.

``--reference`` samples from the paper's own checkpoint. That reproduces the
paper's procedure, not necessarily its bytes: sampling on a different GPU or
PyTorch build can diverge. To rebuild the paper's numbers exactly, use the
fixed samples in ``reference/`` instead, which is what ``evaluate.py`` does
by default.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np                                                  # noqa: E402
import torch                                                        # noqa: E402

from model import config as C                                       # noqa: E402
from model.data import load, to_physical                            # noqa: E402
from model.ddpm import DDPM                                         # noqa: E402
from model.seeding import torch_generator                           # noqa: E402
from model.tcn import UnconditionalTCN                              # noqa: E402


def load_checkpoint(path: Path, device: str):
    """Rebuild the model and schedule from a checkpoint, on EMA weights."""
    ck = torch.load(path, map_location=device, weights_only=False)
    mc = dict(ck["model_config"])
    mc["channel_mults"] = tuple(mc["channel_mults"])
    mc["dilations_per_level"] = tuple(mc["dilations_per_level"])
    model = UnconditionalTCN(**mc).to(device)
    model.load_state_dict(ck["ema"])          # EMA, as every reported result used
    model.eval()
    ddpm = DDPM(model, **{k: v for k, v in ck["ddpm_config"].items()
                          if k != "parameterisation"}).to(device)
    return ddpm, ck


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--airport", required=True, choices=("eham", "lszh"))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--reference", action="store_true",
                     help="sample from the paper's checkpoint")
    src.add_argument("--run", help="sample from a run's own checkpoint")
    ap.add_argument("--name", default=None, help="output run name")
    ap.add_argument("--n", type=int, default=None,
                    help="override the sample count (default: validation size)")
    a = ap.parse_args()

    cfg, machine = C.load()
    device = C.device_for(machine)
    airport = a.airport

    if a.reference:
        ckpt = C.reference_path(cfg, "checkpoint", airport)
    else:
        ckpt = C.run_dir(cfg, a.run, ROOT) / f"ddpm_{airport}.pt"
        if not ckpt.is_file():
            raise SystemExit(f"no checkpoint at {ckpt}")

    d = load(cfg, airport, ROOT, parts=("val",))       # test is never opened
    n = a.n if a.n is not None else len(d["parts"]["val"])

    name = a.name or (f"generate-{airport}-"
                      f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    out = C.stage_dir(cfg, name, ROOT)
    samples_path = C.new_output(out / f"samples_{airport}.npz")
    record_path = C.new_output(out / f"generate_{airport}.json")

    ddpm, ck = load_checkpoint(ckpt, device)
    print(f"  {airport.upper()}  checkpoint {ckpt.name}  device {device}")
    print(f"  {n:,} samples, {ddpm.timesteps} reverse steps, EMA weights")

    gen = torch_generator(cfg["seed"], cfg["substreams"]["generate"]
                          .format(airport=airport), device=device)
    batch = int(machine["sampling"]["batch"])
    chunks, done, t0 = [], 0, time.time()
    with torch.no_grad():
        while done < n:
            k = min(batch, n - done)
            chunks.append(ddpm.sample(k, (4, 200), device=device,
                                      generator=gen).cpu().numpy())
            done += k
            print(f"    {done:,}/{n:,}  {time.time() - t0:.0f}s", flush=True)

    physical = to_physical(np.concatenate(chunks, axis=0), d["scaler"])
    np.savez_compressed(samples_path, X=physical)
    record_path.write_text(json.dumps({
        "airport": airport, "seed": cfg["seed"], "n_samples": n,
        "checkpoint": {"path": str(ckpt.relative_to(ROOT)),
                       "sha256": C.sha256(ckpt), "weights": "ema"},
        "substream": cfg["substreams"]["generate"].format(airport=airport),
        "reverse_steps": ddpm.timesteps, "device": device,
        "seconds": round(time.time() - t0, 1),
        "is_the_paper_sample_set": False,
        "note": ("a fresh sample set; sampling can differ across GPU and "
                 "software versions, so this is not expected to match the "
                 "paper's stored samples byte for byte"),
        "software": {"torch": torch.__version__, "numpy": np.__version__},
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    print(f"\n  wrote {samples_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
