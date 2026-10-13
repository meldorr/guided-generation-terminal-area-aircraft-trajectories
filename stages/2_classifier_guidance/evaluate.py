#!/usr/bin/env python3
"""Measure the holding sweep and rebuild the paper's table and figure.

    python stages/2_classifier_guidance/evaluate.py --name my-check
    python stages/2_classifier_guidance/evaluate.py --name my-check --run my-run

By default this reads the paper's fixed sweep samples and scores them with the
**clean evaluator** at its recorded threshold, reproducing the reported holding
rates. It also checks the scores against the evaluator's own saved
probabilities, so a difference between "the model gives these rates" and "these
are the rates the paper published" cannot hide.

The guiding classifier plays no part here. It steered the sampling; the
measurement belongs to a model that had nothing to do with it.

Fidelity is measured with the same shared code the unconditional stage uses --
the frozen occupancy ruler, diversity and nearest-neighbour distance -- so a
gain in holding rate can be read against what it cost elsewhere.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "stages" / "2_classifier_guidance"))

import numpy as np                                                  # noqa: E402
import torch                                                        # noqa: E402

from classifier import predict_clean                                # noqa: E402
from model import config as C                                       # noqa: E402
from model.classifier import build_clean, compare_holding_probabilities  # noqa: E402
from model.data import load, load_paper_evaluation, to_model_space  # noqa: E402
from model.data import as_the_model_sees_it                         # noqa: E402
from model.metrics import (MetricSpace, diversity, js_distance,     # noqa: E402
                           nearest_neighbour_distance, occupancy,
                           time_monotonic_fraction, total_variation)
from model.motion import KIN, METHOD, kinematics_1hz, motion_summary, resample_1hz  # noqa: E402
from model.seeding import substream                                 # noqa: E402


def scale_key(scale: float) -> str:
    return f"scale_{scale:g}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default=None,
                    help="evaluate this run's sweep instead of the paper's")
    ap.add_argument("--evaluator", default=None,
                    help="run whose clean evaluator to use (default: the paper's)")
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()

    cfg, machine = C.load()
    device = C.device_for(machine)
    h = cfg["holding"]
    airport = h["airport"]
    reference_sweep = a.run is None
    reference_evaluator = a.evaluator is None
    # Only the paper's sweep measured by the paper's evaluator is a
    # reproduction. Either one swapped makes it a new evaluation, and it is
    # not compared with the published numbers.
    paper_reproduction = reference_sweep and reference_evaluator
    out = C.stage_dir(cfg, a.name, ROOT)

    # Any use of a reference file verifies the payload first, whichever half
    # of the pair it is.
    if reference_sweep or reference_evaluator:
        C.verify_reference(cfg, ROOT)

    if reference_sweep:
        sweep_path = ROOT / cfg["reference"]["root"] / "holding/sweep_samples.npz"
    else:
        sweep_path = C.run_dir(cfg, a.run, ROOT) / "sweep_samples.npz"
        if not sweep_path.is_file():
            raise SystemExit(f"no sweep at {sweep_path}")
    samples = np.load(sweep_path)

    if reference_evaluator:
        clf_path = ROOT / cfg["reference"]["root"] / "holding/evaluator_clean.pt"
    else:
        clf_path = C.run_dir(cfg, a.evaluator, ROOT) / "evaluator_clean.pt"
        if not clf_path.is_file():
            raise SystemExit(f"no evaluator at {clf_path}")
    ck = torch.load(clf_path, map_location=device, weights_only=False)
    evaluator = build_clean(ck["config"]).to(device)
    evaluator.load_state_dict(ck["model"])
    evaluator.eval()

    # A threshold belongs to the evaluator that chose it. The paper's is
    # recorded in the configuration; a trained one carries its own.
    if reference_evaluator:
        threshold = float(h["clean_evaluator"]["threshold"])
        threshold_source = "the paper evaluator's recorded threshold"
    else:
        if "threshold" not in ck:
            raise SystemExit(
                f"{clf_path} carries no threshold. An evaluator must select "
                "one on validation and save it; a threshold from another "
                "evaluator does not transfer.")
        threshold = float(ck["threshold"])
        threshold_source = (f"selected on validation for this evaluator "
                            f"({ck.get('threshold_rule', 'unrecorded rule')})")

    # The paper package carries validation/test references plus the frozen
    # training-derived histogram ruler, not training flights. A mixed sweep or
    # evaluator is a new analysis and must use the full data record.
    d = (load_paper_evaluation(cfg, airport, ROOT, with_labels=True)
         if paper_reproduction else
         load(cfg, airport, ROOT, parts=("train", "val", "test"), with_labels=True))
    space = (MetricSpace.from_frozen_edges(d["paths"]["metric_space"])
             if paper_reproduction else
             MetricSpace(d["parts"]["train"], cfg["evaluation"]["occupancy_bins"],
                         cfg["evaluation"]["hist_bins"],
                         tuple(cfg["evaluation"]["edge_percentiles"]),
                         cfg["evaluation"]["edge_pad_fraction"]))
    test_field = occupancy(d["parts"]["test"], space)
    curated = {"validation": float(d["holding"]["val"].mean()),
               "test": float(d["holding"]["test"].mean())}

    scales = [s for s in h["sweep"]["scales"] if scale_key(s) in samples.files]
    stored_probs = None
    if paper_reproduction:
        stored_probs = np.load(
            ROOT / cfg["reference"]["root"] / "holding/evaluator_probabilities.npz")

    rows, failures, probs_out = {}, [], {}
    label = ("paper reproduction" if paper_reproduction else
             "NEW EVALUATION -- not the published result")
    print(f"  sweep {sweep_path.name}, evaluator {clf_path.name}")
    print(f"  threshold {threshold} ({threshold_source})")
    print(f"  {label}")
    print(f"  recorded curated rates: validation {curated['validation']*100:.2f} %, "
          f"test {curated['test']*100:.2f} %\n")
    print(f"   {'scale':>6} {'holding %':>10} {'occupancy JS':>13} "
          f"{'diversity m':>12} {'nn m':>9} {'time %':>7}")

    for scale in scales:
        key = scale_key(scale)
        traj = np.asarray(samples[key], np.float64)
        Xm = torch.from_numpy(to_model_space(traj, d["scaler"])).to(device)
        p = predict_clean(evaluator, Xm)
        probs_out[key] = p.astype(np.float32)
        holding = p >= threshold

        rng = substream(cfg["seed"], f"holding_eval/{scale:g}")
        field = occupancy(traj, space)
        nn = (None if paper_reproduction else
              nearest_neighbour_distance(traj, d["parts"]["train"]))
        row = {
            "n": int(len(traj)),
            "holding_rate": float(holding.mean()),
            "n_holding": int(holding.sum()),
            "mean_probability": float(p.mean()),
            # descriptive: how far this population sits from recorded test
            # traffic. Guidance is expected to move it, so this is context for
            # reading the holding rate, not a criterion anything fails.
            "occupancy_vs_test": {"js": js_distance(field, test_field),
                                  "tv": total_variation(field, test_field),
                                  "role": "descriptive population comparison"},
            "diversity_m": diversity(traj, int(cfg["evaluation"]["diversity_pairs"]),
                                     rng),
            # a screen for near-duplicate copying, not proof of its absence
            "median_nn_to_train_m": (None if nn is None else float(np.median(nn))),
            "nearest_neighbour_note": (
                "not recomputed: paper package excludes training flights"
                if nn is None else "recomputed against the installed training split"),
            "time_monotonic_fraction": time_monotonic_fraction(traj),
        }
        rows[key] = row
        nn_text = ("not bundled" if row["median_nn_to_train_m"] is None
                   else f"{row['median_nn_to_train_m']:,.0f}")
        print(f"   {scale:>6g} {row['holding_rate']*100:>9.2f}% "
              f"{row['occupancy_vs_test']['js']:>13.3f} "
              f"{row['diversity_m']:>12,.0f} "
              f"{nn_text:>9} "
              f"{row['time_monotonic_fraction']*100:>6.1f}%")

        if paper_reproduction:
            reported = cfg["holding_paper_results"]["holding_rates"].get(
                f"{scale:g}")
            if reported is not None:
                row["paper_rate"] = reported
                if abs(row["holding_rate"] - reported) > 1e-12:
                    failures.append(f"scale {scale:g} rate: "
                                    f"{row['holding_rate']!r} vs {reported!r}")
            if key in stored_probs.files:
                comparison = compare_holding_probabilities(p, stored_probs[key], threshold)
                row.update(comparison)
                if comparison["decision_mismatches"]:
                    failures.append(f"scale {scale:g}: "
                                    f"{comparison['decision_mismatches']} holding decisions differ")

    if paper_reproduction:
        checked = sum(row.get("n_decisions_checked", 0) for row in rows.values())
        changed = sum(row.get("decision_mismatches", 0) for row in rows.values())
        drift = max(row.get("max_difference_from_saved_probabilities", 0) for row in rows.values())
        print(f"\n  holding decisions: {checked - changed}/{checked} match the saved reference; "
              f"maximum probability difference {drift:.3g} (diagnostic)")

    np.savez_compressed(C.new_output(out / "evaluator_probabilities.npz"),
                        **probs_out)

    table = ["% Generated by stages/2_classifier_guidance/evaluate.py. Do not edit.",
             "\\begin{tabular}{@{}l" + "r" * len(scales) + "@{}}", "\\toprule",
             "Guidance scale $s_h$ & "
             + " & ".join(f"{s:g}" for s in scales) + " \\\\", "\\midrule",
             "Holding rate (\\%) & "
             + " & ".join(f"{rows[scale_key(s)]['holding_rate'] * 100:.2f}"
                          for s in scales) + " \\\\",
             "\\bottomrule", "\\end{tabular}"]
    table_path = C.new_output(out / "holding_sweep_table.tex")
    table_path.write_text("\n".join(table) + "\n")

    # ---- motion, on the paper's 1 Hz Savitzky-Golay processing ----------
    # Recorded traffic goes through the float32 round trip the existing motion
    # analysis used; generated samples are already stored that way.
    motion_pops = {
        "recorded validation": as_the_model_sees_it(d["parts"]["val"], d["scaler"]),
        "recorded test": as_the_model_sees_it(d["parts"]["test"], d["scaler"]),
    }
    for scale in scales:
        name = "unguided" if scale == 0 else f"guided s_h={scale:g}"
        motion_pops[name] = np.asarray(samples[scale_key(scale)], np.float64)

    motion_pooled, motion_summaries = {}, {}
    for name, traj in motion_pops.items():
        flights = resample_1hz(traj)
        motion_pooled[name] = {"smoothed": kinematics_1hz(flights, True),
                               "raw": kinematics_1hz(flights, False)}
        motion_summaries[name] = motion_summary(traj)

    print(f"\n  motion medians ({METHOD})")
    print(f"   {'population':<22} " + "".join(f"{k.split('_')[0]:>14}"
                                              for k, _l, _f in KIN))
    for name in motion_pops:
        stats = motion_summaries[name]["statistics"]
        print(f"   {name:<22} " + "".join(f"{stats[k]['median']:>14,.3g}"
                                          for k, _l, _f in KIN))

    figures = []
    if not a.no_figure:
        from model.plotting import COLORS, holding_sweep_figure, motion_figure
        figures = holding_sweep_figure(cfg, samples, probs_out, threshold,
                                       d, out,
                                       reference_mode=paper_reproduction)
        shown = ["recorded validation", "recorded test", "unguided"]
        shown += [n for n in motion_pops if n.startswith("guided")][-2:]
        colours = [COLORS["recorded_validation"], COLORS["recorded_test"],
                   COLORS["unconditional"], COLORS["guided"],
                   COLORS["guided_strong"]]
        figures += motion_figure(
            motion_summaries, motion_pooled, out, airport,
            reference_mode=paper_reproduction,
            series=tuple(zip(shown, colours)), stem="holding_motion",
            reference_series="recorded validation")

    doc = {
        "stage": "2_classifier_guidance", "step": "evaluate",
        "mode": ("paper sweep" if reference_sweep else f"run {a.run}")
                 + ("" if reference_evaluator
                    else f", evaluator from run {a.evaluator}"),
        "is_the_paper_result": paper_reproduction,
        "reference_sweep": reference_sweep,
        "reference_evaluator": reference_evaluator,
        "seed": cfg["seed"], "airport": airport,
        "evaluator": {"path": str(clf_path.relative_to(ROOT)),
                      "sha256": C.sha256(clf_path), "threshold": threshold,
                      "threshold_source": threshold_source,
                      "used_for_guidance": False},
        "sweep": {"path": str(sweep_path.relative_to(ROOT)),
                  "sha256": C.sha256(sweep_path)},
        "recorded_curated_rates": curated,
        "motion": {"processing": METHOD,
                   "recorded_convention": "float32 scale and unscale round "
                                          "trip, as the existing analysis used",
                   "summaries": motion_summaries},
        "scales": rows,
        "table": str(table_path.relative_to(ROOT)),
        "figures": [str(f.relative_to(ROOT)) for f in figures],
        "disagreements": failures,
        "written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if not paper_reproduction:
        doc["note"] = (
            "a new evaluation: " +
            ("a fresh sweep" if not reference_sweep else "the paper's sweep") +
            " measured by " +
            ("a freshly trained evaluator" if not reference_evaluator
             else "the paper's evaluator") +
            ". Not the published result, and not compared with it.")
    C.new_output(out / "sweep_evaluation.json").write_text(json.dumps(doc, indent=2))
    for f in figures + [table_path, out / "sweep_evaluation.json"]:
        print(f"\n  wrote {Path(f).relative_to(ROOT)}")

    if paper_reproduction:
        print(f"\n  RESULT: {'PASS' if not failures else 'DISAGREES WITH THE PAPER'}")
        for f in failures:
            print(f"    - {f}")
        return 0 if not failures else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
