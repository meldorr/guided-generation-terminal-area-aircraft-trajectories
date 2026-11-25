#!/usr/bin/env python3
"""Rebuild the manuscript figures with their drawing code.

The seven submitted figures keep their original drawing code. The altitude
figure was added in revision; its JS/TV distances are checked against the
unconditional evaluation before anything is drawn.

Run after the stage evaluations, or pass --diagrams-only without artifacts.
Outputs go to runs/NAME/paper_figures/ and never replace submitted snapshots.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from model import config as C
from model.data import load, load_paper_evaluation
from paper import (altitude, architecture, holding, motion, occupancy, overview,
                   passage, runway)

DIAGRAMS = ("methodology_overview", "tcn_unet_architecture", "runway-passage-diagram")
RESULTS = ("unconditional_occupancy_paper", "holding_sweep_classifier_lszh",
           "stage41_panels_with_test_eham", "conditioned_kinematics_paper",
           altitude.STEM)

#: The altitude figure recomputes the table's histograms from the same arrays
#: and ruler, so its distances should equal the report's. The tolerance only
#: absorbs floating-point order differences; the table prints three decimals.
ALTITUDE_TOLERANCE = 1e-9


def checked_report(path: Path, reference: bool) -> dict:
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run the stage evaluations first, or run.sh local reproduce.")
    doc = json.loads(path.read_text())
    if doc.get("is_the_paper_result") != reference:
        raise SystemExit(f"Evaluation mode does not match the requested samples: {path}")
    failures = (doc.get("disagreements", []) + doc.get("paper_table_disagreements", [])
                + doc.get("reference_checks", {}).get("failures", []))
    if failures:
        raise SystemExit(f"Evaluation failed in {path}: {failures}")
    return doc


def checked_altitude(measured: dict, evaluation: dict) -> None:
    """Refuse an altitude figure whose distances differ from the table's."""
    for airport, pairs in measured.items():
        reported = evaluation["airports"][airport]["measures"]["altitude"]
        for pair, values in pairs.items():
            for key in ("js", "tv"):
                if not math.isclose(values[key], reported[pair][key],
                                    rel_tol=0.0, abs_tol=ALTITUDE_TOLERANCE):
                    raise SystemExit(
                        f"Altitude figure {airport} {pair} {key} = {values[key]!r} "
                        f"differs from the evaluation report {reported[pair][key]!r}.")


def checked_sample(path: Path, expected_hash: str) -> np.ndarray:
    if C.sha256(path) != expected_hash:
        raise SystemExit(f"Samples changed after evaluation: {path}. Evaluate this sample set first.")
    with np.load(path) as z:
        return np.asarray(z["X"], np.float64)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True, help="stage-evaluation output name")
    ap.add_argument("--run", help="new model/sample run; omit for the fixed paper samples")
    ap.add_argument("--diagrams-only", action="store_true")
    a = ap.parse_args()
    cfg, _ = C.load()
    evaluation = C.run_dir(cfg, a.name, ROOT)
    out = evaluation / "paper_figures"
    stems = DIAGRAMS if a.diagrams_only else DIAGRAMS + RESULTS
    manifest = out / "figure_manifest.json"
    mode = "diagrams" if a.diagrams_only else ("paper reference" if a.run is None else f"run {a.run}")
    if manifest.is_file():
        doc = json.loads(manifest.read_text())
        if doc["mode"] != mode or doc["figure_stems"] != list(stems):
            raise SystemExit(f"{out} belongs to a different figure build; use a new --name.")
        required = {f"{stem}.{ext}" for stem in stems for ext in ("pdf", "png")}
        if not required.issubset({entry["path"] for entry in doc["files"]}):
            raise SystemExit(f"Incomplete figure manifest in {out}; use a new --name.")
        for entry in doc["files"]:
            p = out / entry["path"]
            if not p.is_file() or C.sha256(p) != entry["sha256"]:
                raise SystemExit(f"Incomplete or changed figure build: {p}; use a new --name.")
        print(f"Paper figures already complete: {out}")
        return
    # Check every target before writing any figure, including a partial build.
    for stem in stems:
        for ext in ("pdf", "png", "json", "svg"):
            C.new_output(out / f"{stem}.{ext}")

    data, populations, guided, input_hashes = {}, {}, {}, {}
    if not a.diagrams_only:
        reference = a.run is None
        if reference:
            C.verify_reference(cfg, ROOT)
        source = (ROOT / cfg["reference"]["root"] if reference
                  else C.run_dir(cfg, a.run, ROOT))
        reports = {n: checked_report(evaluation / f"{n}.json", reference)
                   for n in ("evaluation", "sweep_evaluation", "runway_evaluation")}
        for airport in cfg["airports"]:
            d = (load_paper_evaluation(cfg, airport, ROOT, with_labels=True) if reference else
                 load(cfg, airport, ROOT, parts=("train", "val", "test"), with_labels=True))
            data[airport] = d
            sample_record = reports["evaluation"]["airports"][airport]["generated_from"]
            p = ROOT / sample_record["path"]
            generated = checked_sample(p, sample_record["sha256"])
            input_hashes[str(p.relative_to(ROOT))] = sample_record["sha256"]
            populations[airport] = {"validation": d["parts"]["val"],
                                    "test": d["parts"]["test"], "generated": generated}
            if reference:
                populations[airport]["metric_space"] = d["paths"]["metric_space"]
            else:
                populations[airport]["train"] = d["parts"]["train"]

        checked_altitude(altitude.measure(populations, cfg, reference),
                         reports["evaluation"])

        h_report = reports["sweep_evaluation"]
        h_path = ROOT / h_report["sweep"]["path"]
        if C.sha256(h_path) != h_report["sweep"]["sha256"]:
            raise SystemExit("Holding samples changed after evaluation; evaluate them first.")
        input_hashes[str(h_path.relative_to(ROOT))] = C.sha256(h_path)
        with np.load(h_path) as z:
            holding_samples = {f"scale_{s:g}": np.asarray(z[f"scale_{s:g}"], np.float64)
                               for s in cfg["holding"]["sweep"]["scales"]}
        with np.load(evaluation / "evaluator_probabilities.npz") as z:
            probabilities = {k: np.asarray(z[k]) for k in z.files}
        for key, x in holding_samples.items():
            if len(probabilities[key]) != len(x):
                raise SystemExit(f"Holding probabilities and samples differ in length: {key}")
        guided["lszh"] = {float(k.removeprefix("scale_")): x for k, x in holding_samples.items()}
        guided["eham"] = {}
        for scale in cfg["runway"]["scales"]:
            p = source / (f"runway/scale_{scale}.npz" if reference else f"runway_scale_{scale}.npz")
            digest = reports["runway_evaluation"]["sample_sha256"][str(scale)]
            guided["eham"][scale] = checked_sample(p, digest)
            input_hashes[str(p.relative_to(ROOT))] = digest

    out.mkdir(parents=True, exist_ok=True)
    for build in (overview.build, architecture.build, passage.build):
        build(out)
    if not a.diagrams_only:
        occupancy.build(out, populations, cfg, reference)
        altitude.build(out, populations, cfg, reference)
        holding.build(out, holding_samples, probabilities,
                      h_report["evaluator"]["threshold"], data["lszh"], cfg["seed"])
        geometry = json.loads((ROOT / cfg["runway"]["geometry"]).read_text())["runways"]
        runway.build(out, guided["eham"], data["eham"]["parts"]["test"],
                     reports["runway_evaluation"], geometry, reference, cfg["seed"])
        motion.build(out, data, guided, reference)
    files = [{"path": str(p.relative_to(out)), "sha256": C.sha256(p)}
             for p in sorted(out.iterdir()) if p.is_file()]
    manifest.write_text(json.dumps({"mode": mode, "figure_stems": list(stems),
                                   "input_samples": input_hashes, "files": files}, indent=2) + "\n")
    print(f"Rebuilt {len(stems)} manuscript figures: {out}")


if __name__ == "__main__":
    main()
