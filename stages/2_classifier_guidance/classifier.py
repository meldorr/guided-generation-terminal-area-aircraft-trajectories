#!/usr/bin/env python3
"""Train and evaluate the two holding classifiers.

    python stages/2_classifier_guidance/classifier.py --name my-check
    python stages/2_classifier_guidance/classifier.py --name my-check --test
    python stages/2_classifier_guidance/classifier.py --name my-run --train

By default this loads and evaluates the paper's two checkpoints. Clean scores
are checked against the paper; noisy bands draw device-specific noise, so their
score differences are recorded as a new noise evaluation. ``--train`` trains
both from scratch instead, into a named run; ``--test`` additionally opens the held-out split, which the paper does
only after the settings are fixed.

TWO CLASSIFIERS, AND WHY
------------------------
The **noisy** classifier reads a noised trajectory and its diffusion timestep;
its input gradient is the guidance signal. It is scored in four noise bands,
because guidance queries it at every reverse step and most of those steps are
noisy -- a classifier accurate only on clean data would be useless where the
shape of the trajectory is still being decided.

The **clean** evaluator reads a finished trajectory and has no timestep input
at all. It measures holding rates and never guides. Keeping the two apart is
the point: the guiding classifier is not allowed to mark its own work.

Both use the manually corrected labels, and the single ``unsure`` flight is
excluded from training and from every score. Calling it negative would put an
ambiguous case in the majority class and flatter the classifier; calling it
positive would do the reverse.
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
from model.classifier import (CleanTrajectoryClassifier, HOLDING_CLASS,  # noqa: E402
                              TrajectoryClassifier, build_clean, build_noisy,
                              metrics, n_parameters)
from model.data import load, load_paper_evaluation, to_model_space  # noqa: E402
from model.ddpm import ForwardSchedule                              # noqa: E402
from model.seeding import substream, torch_generator                # noqa: E402

BANDS = ("clean", "low", "medium", "high")


def labelled(d: dict, part: str) -> tuple[np.ndarray, np.ndarray]:
    """Trajectories and labels for the flights whose label is known."""
    known = d["holding_known"][part]
    return d["parts"][part][known], d["holding"][part][known]


@torch.no_grad()
def predict_noisy(clf, X: torch.Tensor, t: torch.Tensor, batch: int = 512):
    out = []
    for i in range(0, len(X), batch):
        logits = clf(X[i:i + batch], t[i:i + batch])
        out.append(torch.softmax(logits, 1)[:, HOLDING_CLASS].cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def predict_clean(clf, X: torch.Tensor, batch: int = 512):
    out = []
    for i in range(0, len(X), batch):
        logits = clf(X[i:i + batch])
        out.append(torch.softmax(logits, 1)[:, HOLDING_CLASS].cpu().numpy())
    return np.concatenate(out)


def evaluate_noisy(cfg, clf, schedule, X: torch.Tensor, y: np.ndarray,
                   device) -> dict:
    """Clean metrics plus one set per diffusion-noise band.

    Each band draws its timesteps and its noise from a recorded substream, so
    the draws repeat within one backend and do not depend on other consumers.
    PyTorch's CPU, CUDA and MPS generators do not promise the same normal draws
    across backends. These scores are a new noise evaluation, even when the
    checkpoint and seed match the paper.
    """
    clf.eval()
    seed, sub = cfg["seed"], cfg["holding"]["substreams"]
    n = len(X)
    out = {"clean": metrics(y, predict_noisy(
        clf, X, torch.zeros(n, dtype=torch.long, device=device)))}
    for band, (lo, hi) in cfg["holding"]["guidance_classifier"]["noise_bands"].items():
        rng = substream(seed, sub["classifier_eval"].format(band=band))
        t = torch.from_numpy(rng.integers(lo, hi, size=n)).to(device).long()
        g = torch_generator(seed, sub["classifier_eval_noise"].format(band=band),
                            device=str(device))
        noise = torch.randn(X.shape, generator=g, device=device)
        out[band] = metrics(y, predict_noisy(
            clf, schedule.noised(X, t, noise), t))
        out[band]["t_range"] = [lo, hi]
    return out


def train_noisy(cfg, machine, d, schedule, device, out_dir: Path) -> Path:
    """Balanced-batch training over every diffusion noise level."""
    spec = cfg["holding"]["guidance_classifier"]
    seed = cfg["seed"]
    Xtr, ytr = labelled(d, "train")
    Xtr = torch.from_numpy(to_model_space(Xtr, d["scaler"])).to(device)
    Xva, yva = labelled(d, "val")
    Xva = torch.from_numpy(to_model_space(Xva, d["scaler"])).to(device)

    # The original did not seed this one: it built the classifier from
    # whatever global torch state happened to be current, so its initial
    # weights cannot be reproduced. Seeding from a named stream makes a fresh
    # run repeatable; it does not recover the original initialisation, and the
    # paper's own checkpoint is shipped for that. This exception applies to
    # the noisy classifier only -- the clean evaluator seeded itself.
    torch.manual_seed(torch_generator(seed, "clf_init/lszh").initial_seed())
    clf = TrajectoryClassifier(channels=4, width=spec["width"],
                               time_dim=spec["time_dim"],
                               n_layers=spec["n_layers"]).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=spec["lr"],
                            weight_decay=spec["weight_decay"])
    # The original's two streams, by their original names: one for the batch
    # indices, one for the timestep and the noise, drawn in that order.
    idx_rng = substream(seed, cfg["holding"]["substreams"]["classifier_batches"])
    gen = torch_generator(seed, cfg["holding"]["substreams"]["classifier_train"],
                          device=str(device))
    pos, neg = np.flatnonzero(ytr), np.flatnonzero(~ytr)
    half = spec["holding_per_batch"]
    every = int(spec["eval_every"])
    best, history = None, []

    for step in range(1, int(spec["steps"]) + 1):
        clf.train()
        # balanced batch: half holding, half not, with replacement
        bi = np.concatenate([pos[idx_rng.integers(0, len(pos), half)],
                             neg[idx_rng.integers(0, len(neg), half)]])
        xb = Xtr[bi]
        t = torch.randint(0, schedule.timesteps, (len(bi),), generator=gen,
                          device=device)
        noise = torch.randn(xb.shape, generator=gen, device=device)
        yb = torch.from_numpy(ytr[bi].astype(np.int64)).to(device)
        loss = torch.nn.functional.cross_entropy(
            clf(schedule.noised(xb, t, noise), t), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % every == 0 or step == int(spec["steps"]):
            clean = metrics(yva, predict_noisy(
                clf, Xva, torch.zeros(len(Xva), dtype=torch.long, device=device)))
            history.append({"step": step, "loss": float(loss),
                            "val_clean_auprc": clean["auprc"]})
            print(f"    step {step:>6}  loss {float(loss):.4f}  "
                  f"val clean AUPRC {clean['auprc']:.4f}", flush=True)
            # selection on validation AUPRC only; the test split is untouched
            if best is None or clean["auprc"] > best["auprc"]:
                best = {"step": step, "auprc": clean["auprc"],
                        "state": {k: v.detach().cpu().clone()
                                  for k, v in clf.state_dict().items()}}

    path = C.new_output(out_dir / "classifier_noisy.pt")
    torch.save({"model": best["state"], "config": clf.config(),
                "step": best["step"], "seed": seed,
                "selection_rule": spec["selection"],
                "parameters": n_parameters(clf), "history": history,
                "is_the_paper_model": False}, path)
    print(f"  selected step {best['step']} on validation clean AUPRC")
    return path


def choose_threshold(y: np.ndarray, p: np.ndarray) -> dict:
    """The threshold that maximises F1 on the **validation** split.

    Selected on validation alone and then used unchanged on test and on
    generated samples. Choosing it on either of those would tune the measuring
    instrument on what it is about to measure.
    """
    candidates = np.unique(np.round(p, 4))
    best = max(((metrics(y, p, float(t))["f1"], float(t)) for t in candidates),
               key=lambda pair: (pair[0], -pair[1]))
    return {"rule": "maximum F1 on the validation split", "threshold": best[1],
            "validation_f1": best[0], "selected_on": "validation"}


def train_clean(cfg, d, device, out_dir: Path) -> Path:
    """The evaluator: clean trajectories only, no timestep anywhere."""
    spec = cfg["holding"]["clean_evaluator"]
    seed = cfg["seed"]
    Xtr, ytr = labelled(d, "train")
    Xtr = torch.from_numpy(to_model_space(Xtr, d["scaler"])).to(device)
    Xva, yva = labelled(d, "val")
    Xva = torch.from_numpy(to_model_space(Xva, d["scaler"])).to(device)

    # The evaluator's own procedure: a plain seed before the model is built,
    # and its own named batch stream. Unlike the noisy classifier, this one
    # seeded itself, so a fresh run starts from the same initialisation the
    # original did.
    torch.manual_seed(seed)
    clf = CleanTrajectoryClassifier(channels=4, width=spec["width"],
                                    n_layers=spec["n_layers"]).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=spec["lr"], weight_decay=1e-4)
    rng = substream(seed, cfg["holding"]["substreams"]["clean_batches"])
    pos, neg = np.flatnonzero(ytr), np.flatnonzero(~ytr)
    half = int(spec["batch"]) // 2
    every = int(spec["eval_every"])
    best, history = None, []

    for step in range(1, int(spec["steps"]) + 1):
        clf.train()
        bi = np.concatenate([pos[rng.integers(0, len(pos), half)],
                             neg[rng.integers(0, len(neg), half)]])
        yb = torch.from_numpy(ytr[bi].astype(np.int64)).to(device)
        loss = torch.nn.functional.cross_entropy(clf(Xtr[bi]), yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % every == 0 or step == int(spec["steps"]):
            m = metrics(yva, predict_clean(clf, Xva))
            history.append({"step": step, "loss": float(loss),
                            "val_auprc": m["auprc"]})
            print(f"    step {step:>6}  loss {float(loss):.4f}  "
                  f"val AUPRC {m['auprc']:.4f}", flush=True)
            if best is None or m["auprc"] > best["auprc"]:
                best = {"step": step, "auprc": m["auprc"],
                        "state": {k: v.detach().cpu().clone()
                                  for k, v in clf.state_dict().items()}}

    # the threshold belongs to THIS evaluator and travels with its weights
    clf.load_state_dict(best["state"])
    clf.eval()
    thr = choose_threshold(yva, predict_clean(clf, Xva))

    path = C.new_output(out_dir / "evaluator_clean.pt")
    torch.save({"model": best["state"], "config": clf.config(),
                "step": best["step"], "seed": seed,
                "parameters": n_parameters(clf), "history": history,
                "threshold": thr["threshold"], "threshold_rule": thr["rule"],
                "threshold_selected_on": "validation",
                "validation_f1": thr["validation_f1"],
                "used_for_guidance": False,
                "is_the_paper_model": False}, path)
    print(f"  selected step {best['step']} on validation AUPRC; "
          f"threshold {thr['threshold']:.4f} ({thr['rule']}), "
          f"validation F1 {thr['validation_f1']:.4f}")
    return path


def load_reference(cfg, device):
    """Both paper checkpoints, after the reference payload is verified."""
    C.verify_reference(cfg, ROOT)
    root = ROOT / cfg["reference"]["root"]
    nk = torch.load(root / "holding/classifier_noisy.pt", map_location=device,
                    weights_only=False)
    noisy = build_noisy(nk["config"]).to(device)
    noisy.load_state_dict(nk["model"])
    noisy.eval()
    ck = torch.load(root / "holding/evaluator_clean.pt", map_location=device,
                    weights_only=False)
    clean = build_clean(ck["config"]).to(device)
    clean.load_state_dict(ck["model"])
    clean.eval()
    return (noisy, nk), (clean, ck)


def compare_reference_scores(cfg, part: str, bands: dict, clean: dict):
    """Clean scores are regression checks; new noisy draws are diagnostics."""
    want = cfg["holding_paper_results"]
    failures, noisy_differences = [], []
    for band in BANDS:
        for stat in ("auprc", "auroc"):
            got, ref = bands[band][stat], want[f"classifier_{part}"][band][stat]
            if not np.isfinite(got) or not 0 <= got <= 1:
                failures.append(f"{part} {band} {stat}: invalid score {got!r}")
            elif abs(got - ref) > 1e-9 * max(abs(ref), 1e-12):
                detail = {"split": part, "band": band, "metric": stat,
                          "recomputed": got, "published": ref,
                          "difference": got - ref}
                if band == "clean":
                    failures.append(f"{part} {band} {stat}: {got!r} vs {ref!r}")
                else:
                    noisy_differences.append(detail)
    for stat in ("auprc", "auroc"):
        got, ref = clean[stat], want["clean_evaluator"][part][stat]
        if not np.isfinite(got) or abs(got - ref) > 1e-9 * max(abs(ref), 1e-12):
            failures.append(f"{part} clean evaluator {stat}: {got!r} vs {ref!r}")
    return failures, noisy_differences


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--train", action="store_true",
                    help="train both classifiers instead of loading the paper's")
    source.add_argument("--run", help="score both classifiers from this new run")
    ap.add_argument("--resume", action="store_true",
                    help="with --train, reuse completed classifier checkpoints")
    ap.add_argument("--steps", type=int, default=None,
                    help="override both step counts (smoke runs only)")
    ap.add_argument("--test", action="store_true",
                    help="also score the held-out split")
    a = ap.parse_args()
    if a.resume and not a.train:
        ap.error("--resume requires --train")
    if a.steps is not None and (not a.train or a.steps <= 0):
        ap.error("--steps requires --train and a positive count")
    reference_mode = not a.train and a.run is None

    cfg, machine = C.load()
    device = C.device_for(machine)
    out = C.stage_dir(cfg, a.name, ROOT)
    C.new_output(out / "classifier.json")
    C.new_output(out / "classifier_table.tex")
    if a.train and not a.resume:
        C.new_output(out / "classifier_noisy.pt")
        C.new_output(out / "evaluator_clean.pt")
    airport = cfg["holding"]["airport"]
    parts = ("train", "val", "test") if a.test else ("train", "val")
    # Fixed checkpoint scoring needs only labelled validation/test traffic.
    # Training and any new model score keep using the complete dataset.
    d = (load_paper_evaluation(cfg, airport, ROOT, with_labels=True)
         if reference_mode else
         load(cfg, airport, ROOT, parts=parts, with_labels=True))

    # The forward schedule comes from the configuration, so classifier
    # training does not wait for, or depend on, unconditional training.
    schedule = ForwardSchedule.from_config(cfg).to(device)

    if a.train:
        if a.steps:
            cfg["holding"]["guidance_classifier"]["steps"] = a.steps
            cfg["holding"]["clean_evaluator"]["steps"] = a.steps
            print(f"  SMOKE RUN: {a.steps} steps each; not paper models")
        noisy_path, clean_path = out / "classifier_noisy.pt", out / "evaluator_clean.pt"
        if not noisy_path.exists():
            print("  training the noisy guidance classifier")
            noisy_path = train_noisy(cfg, machine, d, schedule, device, out)
        if not clean_path.exists():
            print("  training the clean holding evaluator")
            clean_path = train_clean(cfg, d, device, out)
    elif a.run:
        source_dir = C.run_dir(cfg, a.run, ROOT)
        noisy_path, clean_path = source_dir / "classifier_noisy.pt", source_dir / "evaluator_clean.pt"

    if not reference_mode:
        nk = torch.load(noisy_path, map_location=device, weights_only=False)
        noisy = build_noisy(nk["config"]).to(device)
        noisy.load_state_dict(nk["model"]); noisy.eval()
        ck = torch.load(clean_path, map_location=device, weights_only=False)
        clean = build_clean(ck["config"]).to(device)
        clean.load_state_dict(ck["model"]); clean.eval()
    else:
        (noisy, nk), (clean, ck) = load_reference(cfg, device)
        print(f"  paper checkpoints: noisy step {nk['step']}, "
              f"{n_parameters(noisy):,} parameters; clean "
              f"{n_parameters(clean):,} parameters")

    # The paper's evaluator has its recorded threshold; a freshly trained one
    # carries its own, chosen on validation. They are not interchangeable.
    if not reference_mode:
        if "threshold" not in ck:
            raise SystemExit("new clean evaluator has no saved validation threshold")
        threshold = float(ck["threshold"])
        threshold_source = "selected on validation by maximum F1 for this evaluator"
    else:
        threshold = float(cfg["holding"]["clean_evaluator"]["threshold"])
        threshold_source = "the paper evaluator's recorded threshold"
    report = {"threshold": threshold, "threshold_source": threshold_source}
    failures, noisy_differences = [], []
    print(f"  scoring device: {device}; noisy bands use fresh device-specific noise")
    for part in ("validation", "test") if a.test else ("validation",):
        key = "val" if part == "validation" else part
        X, y = labelled(d, key)
        Xm = torch.from_numpy(to_model_space(X, d["scaler"])).to(device)
        bands = evaluate_noisy(cfg, noisy, schedule, Xm, y, device)
        clean_m = metrics(y, predict_clean(clean, Xm), threshold)
        report[part] = {"n": int(len(y)), "n_holding": int(y.sum()),
                        "n_unsure_excluded": int((~d["holding_known"][key]).sum()),
                        "guidance_classifier": bands,
                        "clean_evaluator": clean_m}

        print(f"\n== {part}   {len(y):,} flights, {int(y.sum())} holding")
        print(f"   {'band':<8} {'AUPRC':>8} {'AUROC':>8}")
        for band in BANDS:
            print(f"   {band:<8} {bands[band]['auprc']:>8.4f} "
                  f"{bands[band]['auroc']:>8.4f}")
        print(f"   chance   {float(y.mean()):>8.4f} {0.5:>8.4f}")
        print(f"   clean evaluator  AUPRC {clean_m['auprc']:.4f}  "
              f"AUROC {clean_m['auroc']:.4f}  at threshold {threshold} "
              f"({threshold_source})")

        if reference_mode:
            clean_failures, noise_changes = compare_reference_scores(cfg, part, bands, clean_m)
            failures.extend(clean_failures)
            noisy_differences.extend(noise_changes)

    # ---- the paper's classifier-performance table ------------------------
    parts = ["validation", "test"] if a.test else ["validation"]
    head = " & ".join(f"\\multicolumn{{{len(parts)}}}{{c}}{{{m}}}"
                      for m in ("AUPRC", "AUROC"))
    table = [
        "% Generated by stages/2_classifier_guidance/classifier.py. Do not edit.",
        "% Noisy rows are measured using fresh device-specific noise; they may differ from the published table.",
        "\\begin{tabular}{@{}l" + "c" * (2 * len(parts)) + "@{}}", "\\toprule",
        f"& {head} \\\\",
        f"\\cmidrule(lr){{2-{1 + len(parts)}}}"
        f"\\cmidrule(lr){{{2 + len(parts)}-{1 + 2 * len(parts)}}}",
        "Noise band & " + " & ".join(p.capitalize() for p in parts * 2) + " \\\\",
        "\\midrule"]
    for band in BANDS:
        cells = [f"{report[p]['guidance_classifier'][band][stat]:.4f}".lstrip("0")
                 for stat in ("auprc", "auroc") for p in parts]
        table.append(f"{band.capitalize():<7}& " + " & ".join(cells) + " \\\\")
    chance = [f"{report[p]['guidance_classifier']['clean']['prevalence']:.4f}"
              .lstrip("0") for p in parts] + [".5000"] * len(parts)
    table += ["Chance & " + " & ".join(chance) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
    table_path = C.new_output(out / "classifier_table.tex")
    table_path.write_text("\n".join(table) + "\n")

    doc = {"stage": "2_classifier_guidance", "step": "classifier",
           "mode": "fresh training" if a.train else (f"run {a.run}" if a.run else "paper checkpoints"),
           "is_the_paper_result": reference_mode,
           "seed": cfg["seed"], "airport": airport,
           "unsure_policy": "excluded from training and from every score",
           "forward_schedule": "built from configs/paper.yaml; no DDPM weights "
                               "are loaded to train or score a classifier",
           "test_split_opened": bool(a.test),
           "results": report, "table": str(table_path.relative_to(ROOT)),
           "scoring_device": str(device),
           "noisy_band_evaluation": "fresh device-specific noise; not an exact replay of the paper's noisy inputs",
           "noisy_band_differences_from_paper": noisy_differences,
           "disagreements": failures,
           "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    C.new_output(out / "classifier.json").write_text(json.dumps(doc, indent=2))
    print(f"\n  wrote {table_path.relative_to(ROOT)}")
    print(f"  wrote {(out / 'classifier.json').relative_to(ROOT)}")
    if reference_mode:
        if noisy_differences:
            print(f"  {len(noisy_differences)} noisy-band scores differ under the new noise draw; "
                  "recorded in classifier.json, not treated as clean-score failures")
        print(f"  RESULT: {'PASS' if not failures else 'DISAGREES WITH THE PAPER'}")
        for f in failures:
            print(f"    - {f}")
        return 0 if not failures else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
