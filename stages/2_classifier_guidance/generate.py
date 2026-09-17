#!/usr/bin/env python3
"""Generate the holding-guidance sweep from the frozen Zurich DDPM.

    python stages/2_classifier_guidance/generate.py --name my-run --reference
    python stages/2_classifier_guidance/generate.py --name my-run --run my-run
    python stages/2_classifier_guidance/generate.py --name smoke --reference \
        --scales 0 32 --n 8

MATCHED NOISE IS THE POINT
---------------------------
Every scale draws from the **same** noise: batch ``k`` of every condition uses
the substream ``guidance/lszh/val/batch{k}``, so all conditions start from
identical Gaussian draws and take identical per-step noise. The only difference
between two scales is the guidance term, which makes the sweep a paired
comparison rather than several independent samples -- and that matters when the
effect being measured is a few percentage points of holding rate.

Scale 0 is therefore ordinary unguided sampling, bit for bit, and serves as the
baseline every other scale is read against.

The guiding classifier never scores what it produced; ``evaluate.py`` measures
the result with the separate clean evaluator.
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
sys.path.insert(0, str(ROOT / "stages" / "1_unconditional"))

import numpy as np                                                  # noqa: E402
import torch                                                        # noqa: E402

from generate import load_checkpoint                                # noqa: E402
from model import config as C                                       # noqa: E402
from model.classifier import build_noisy, n_parameters              # noqa: E402
from model.data import load, to_physical                            # noqa: E402
from model.guidance import classifier_grad_fn, guided_sample        # noqa: E402
from model.seeding import torch_generator                           # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="output run name")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--reference", action="store_true",
                     help="use the paper's DDPM and guidance classifier")
    src.add_argument("--run", help="use that run's own checkpoints")
    ap.add_argument("--scales", type=float, nargs="*", default=None)
    ap.add_argument("--n", type=int, default=None,
                    help="samples per scale (default: the paper's count)")
    a = ap.parse_args()

    cfg, machine = C.load()
    device = C.device_for(machine)
    h = cfg["holding"]
    airport = h["airport"]
    scales = a.scales if a.scales is not None else h["sweep"]["scales"]
    n = a.n if a.n is not None else int(h["sweep"]["n_per_scale"])
    is_smoke = a.scales is not None or a.n is not None

    if a.reference:
        ddpm_path = C.reference_path(cfg, "checkpoint", airport, ROOT)
        clf_path = ROOT / cfg["reference"]["root"] / "holding/classifier_noisy.pt"
    else:
        run = C.run_dir(cfg, a.run, ROOT)
        ddpm_path = run / f"ddpm_{airport}.pt"
        clf_path = run / "classifier_noisy.pt"
        for p in (ddpm_path, clf_path):
            if not p.is_file():
                raise SystemExit(f"missing {p}")

    out = C.stage_dir(cfg, a.name, ROOT)
    samples_path = C.new_output(out / "sweep_samples.npz")
    record_path = C.new_output(out / "sweep.json")

    ddpm, _ = load_checkpoint(ddpm_path, device)
    ck = torch.load(clf_path, map_location=device, weights_only=False)
    clf = build_noisy(ck["config"]).to(device)
    clf.load_state_dict(ck["model"])
    clf.eval()
    grad_fn = classifier_grad_fn(clf)

    d = load(cfg, airport, ROOT, parts=("val",))
    batch = int(machine["sampling"]["batch"])
    stream = h["substreams"]["guidance"]

    print(f"  {airport.upper()}  DDPM {ddpm_path.name}, classifier "
          f"{clf_path.name} ({n_parameters(clf):,} parameters), device {device}")
    print(f"  {n:,} samples at each of {len(scales)} scales, matched noise")
    if is_smoke:
        print("  SMOKE RUN: reduced sweep; not the paper's sample set")

    samples, t0 = {}, time.time()
    for scale in scales:
        chunks, done, k = [], 0, 0
        while done < n:
            size = min(batch, n - done)
            # batch k of EVERY scale draws from the same substream
            gen = torch_generator(cfg["seed"], stream.format(batch=k),
                                  device=str(device))
            chunks.append(guided_sample(ddpm, size, (4, 200), device=device,
                                        generator=gen, grad_fn=grad_fn,
                                        scale=float(scale)).cpu().numpy())
            done += size
            k += 1
        physical = to_physical(np.concatenate(chunks, axis=0), d["scaler"])
        samples[f"scale_{scale:g}"] = physical.astype(np.float32)
        print(f"    scale {scale:>6g}  {done:,} samples  "
              f"{time.time() - t0:.0f}s", flush=True)

    np.savez_compressed(samples_path, **samples)
    record_path.write_text(json.dumps({
        "stage": "2_classifier_guidance", "step": "generate",
        "airport": airport, "seed": cfg["seed"],
        "scales": [float(s) for s in scales], "n_per_scale": n,
        "matched_noise": f"batch k of every scale uses {stream}",
        "scale_zero_is_unguided": True,
        "ddpm": {"path": str(ddpm_path.relative_to(ROOT)),
                 "sha256": C.sha256(ddpm_path), "weights": "ema"},
        "guidance_classifier": {"path": str(clf_path.relative_to(ROOT)),
                                "sha256": C.sha256(clf_path),
                                "role": "guidance only; never scores a sample"},
        "is_the_paper_sample_set": False,
        "note": ("a fresh sweep; sampling can differ across GPU and software "
                 "versions, so this is not expected to match the paper's "
                 "stored samples byte for byte"),
        "device": device, "seconds": round(time.time() - t0, 1),
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    print(f"\n  wrote {samples_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
