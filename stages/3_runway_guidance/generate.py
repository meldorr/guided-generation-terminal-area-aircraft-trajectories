#!/usr/bin/env python3
"""Generate the four runway-passage conditions, without training another model.

Use --reference for the paper checkpoint, or --run NAME for a new EHAM model.
Outputs are fresh samples, never a replacement for the paper's stored samples.
--scales can run one condition at a time; every condition uses matched noise.
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "stages/1_unconditional"))

import numpy as np
import torch
from generate import load_checkpoint
from model import config as C
from model.data import load, to_physical
from model.seeding import torch_generator
from model.tube import tube_cost


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--reference", action="store_true")
    src.add_argument("--run")
    ap.add_argument("--scales", type=float, nargs="+", default=None)
    ap.add_argument("--n", type=int, default=None)
    a = ap.parse_args()
    cfg, machine = C.load()
    r = cfg["runway"]
    scales = r["scales"] if a.scales is None else a.scales
    if len(set(scales)) != len(scales) or any(s not in r["scales"] for s in scales):
        raise SystemExit("use distinct fixed scales: 0, 100, 300, 800")
    n = r["n_per_scale"] if a.n is None else a.n
    batch = int(machine["sampling"]["batch"])
    if n <= 0 or batch <= 0:
        raise SystemExit("sample count and sampling batch must be positive")
    dev = C.device_for(machine)
    checkpoint = (C.reference_path(cfg, "checkpoint", "eham", ROOT) if a.reference
                  else C.run_dir(cfg, a.run, ROOT) / "ddpm_eham.pt")
    out = C.stage_dir(cfg, a.name, ROOT)
    for scale in scales:
        for ext in ("npz", "json"):
            C.new_output(out / f"runway_scale_{scale:g}.{ext}")
    d = load(cfg, "eham", ROOT, parts=("val",))
    geometry = json.loads((ROOT / r["geometry"]).read_text())["runways"][r["target"]]
    ddpm, ck = load_checkpoint(checkpoint, dev)
    if ck.get("airport") != "eham":
        raise SystemExit("runway guidance requires an EHAM checkpoint")
    cost = tube_cost(d["scaler"], geometry["threshold_xy_m"], geometry["heading_deg"])
    stream = r["substream"]
    # Runtime check, not just a claim in the generation record.
    kwargs = dict(n=2, shape=(4, 200), device=dev)
    plain = ddpm.sample(**kwargs, generator=torch_generator(cfg["seed"], "tube/eham/18c/matched/parity", device=dev))
    zero = ddpm.sample(**kwargs, generator=torch_generator(cfg["seed"], "tube/eham/18c/matched/parity", device=dev), grad_fn=cost, grad_scale=0.)
    if not torch.equal(plain, zero):
        raise AssertionError("zero-scale sampling differs from ordinary DDPM sampling")
    print(f"EHAM {dev}, {n} per scale, batch {batch}; scale-zero parity passed", flush=True)
    for scale in scales:
        chunks, t0 = [], time.time()
        for k, start in enumerate(range(0, n, batch)):
            gen = torch_generator(cfg["seed"], stream.format(batch=k), device=dev)
            x = ddpm.sample(min(batch, n-start), (4, 200), device=dev,
                            generator=gen, grad_fn=cost, grad_scale=float(scale))
            chunks.append(to_physical(x.cpu().numpy(), d["scaler"]).astype(np.float32))
        samples = np.concatenate(chunks)
        path = C.new_output(out / f"runway_scale_{scale:g}.npz")
        np.savez_compressed(path, X=samples)
        record = dict(stage="3_runway_guidance", scale=scale, n=n, seed=cfg["seed"],
                      batch=batch, noise_substream=stream, geometry=geometry,
                      scale_zero_parity=True, sample_sha256=C.sha256(path),
                      checkpoint_sha256=C.sha256(checkpoint), weights="ema",
                      is_the_paper_sample_set=False, filtered=False,
                      device=dev, seconds=time.time()-t0)
        C.new_output(out / f"runway_scale_{scale:g}.json").write_text(json.dumps(record, indent=2)+"\n")
        print(f"scale {scale:g}: saved {n} samples, {record['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
