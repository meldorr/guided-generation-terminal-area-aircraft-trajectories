#!/usr/bin/env python3
"""Rebuild runway compliance, diagnostics and figures from fixed or fresh samples.

Default: the paper's four fixed populations. --run NAME: a new sweep, clearly
labelled and never tested for equality to the paper's scientific outcomes.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from model import config as C
from model.data import load, load_paper_evaluation, as_the_model_sees_it
from model.metrics import diversity, nearest_neighbour_distance, time_monotonic_fraction
from model.motion import kinematics_1hz, motion_summary, resample_1hz
from model.runway_metrics import angular_difference, assign_runways, counts, final_heading, occupancy_difference
from model.seeding import substream
from model.tube import passage


def compliance(x, target):
    p = passage(x, target["threshold_xy_m"], target["heading_deg"])
    return {"n": len(x), "ordered_passage": float(p["ordered"].mean()),
            "at_least_two_points_inside": float((p["inside_counts"] >= 2).mean()),
            "endpoint_compliance": float(p["endpoint_in_region"].mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", required=True)
    ap.add_argument("--run", default=None)
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    cfg, _ = C.load()
    r = cfg["runway"]
    out = C.stage_dir(cfg, a.name, ROOT)
    # Refuse a completed or partial evaluation rather than overwriting it.
    outputs = ["runway_evaluation.json", "runway_sweep_table.tex"]
    if not a.no_figure:
        outputs += [f"{s}.{e}" for s in ("runway_passage", "runway_motion_eham") for e in ("pdf", "png")]
    for p in outputs:
        C.new_output(out / p)
    reference = a.run is None
    if reference:
        C.verify_reference(cfg, ROOT)
        base = ROOT / cfg["reference"]["root"] / "runway"
    else:
        base = C.run_dir(cfg, a.run, ROOT)
    samples, hashes, records = {}, {}, []
    for scale in r["scales"]:
        path = base / (f"scale_{scale}.npz" if reference else f"runway_scale_{scale}.npz")
        x = np.asarray(np.load(path)["X"], np.float64)
        if x.ndim != 3 or x.shape[1:] != (200, 4) or not len(x) or not np.isfinite(x).all():
            raise ValueError(f"invalid trajectories in {path}")
        samples[scale], hashes[str(scale)] = x, C.sha256(path)
        if not reference:
            record = json.loads(path.with_suffix(".json").read_text())
            if record["sample_sha256"] != hashes[str(scale)] or record["scale"] != scale or record["n"] != len(x):
                raise ValueError(f"sample or scale does not match {path.with_suffix('.json')}")
            records.append(record)
    if not reference:
        for key in ("n", "seed", "batch", "noise_substream", "checkpoint_sha256", "geometry"):
            if any(rec[key] != records[0][key] for rec in records):
                raise ValueError(f"the four scales are not a matched sweep: {key} differs")

    geometry = json.loads((ROOT / r["geometry"]).read_text())["runways"]
    target = geometry[r["target"]]
    d = (load_paper_evaluation(cfg, "eham", ROOT) if reference else
         load(cfg, "eham", ROOT, parts=("train", "val", "test"), with_labels=True))
    labels = {flight_id: label for part in ("val", "test")
              for flight_id, label in zip(d["flight_ids"][part], d["labels"][part])}
    recorded, ref18c = {}, {}
    for part in ("val", "test"):
        x = d["parts"][part]
        mask = np.array([labels[f] == r["target"] for f in d["flight_ids"][part]])
        ref18c[part] = x[mask]
        recorded[part] = {"all": compliance(x, target), "18C": compliance(x[mask], target),
                          "runway_assignment": counts(assign_runways(x, geometry))}

    rows, assignments, failures = [], {}, []
    expected = json.loads((ROOT / r["paper_results"]).read_text())
    checked, max_difference = 0, 0.

    def check(got, want, path):
        nonlocal checked, max_difference
        if isinstance(want, dict):
            for key, value in want.items():
                check(got[key], value, f"{path}/{key}")
        elif isinstance(want, (int, float)):
            checked += 1
            delta = abs(float(got)-float(want))
            max_difference = max(max_difference, delta)
            if not np.isclose(got, want, rtol=1e-10, atol=1e-10):
                failures.append(f"{path}: {got} != {want}")
        elif got != want:
            failures.append(f"{path}: {got} != {want}")

    print("Paper reproduction" if reference else "NEW EVALUATION — not the published result", flush=True)
    for scale, x in samples.items():
        assignments[scale] = assign_runways(x, geometry)
        hdg = np.abs(angular_difference(final_heading(x), target["heading_deg"]))
        published = (next(v for v in expected["conditions"] if v["scale"] == scale)
                     if reference else None)
        row = {"scale": float(scale), **compliance(x, target),
               "final_heading_error_deg": {"median": float(np.median(hdg)), "p95": float(np.percentile(hdg, 95))},
               "time": {"monotonic_flight_rate": time_monotonic_fraction(x),
                        "nonpositive_interval_rate": float((np.diff(x[:, :, 3], axis=1) <= 0).mean())},
               "occupancy_vs_test_18c": occupancy_difference(x, ref18c["test"]),
               "occupancy_vs_all_test": occupancy_difference(x, d["parts"]["test"]),
               "diversity_m": diversity(x, cfg["evaluation"]["diversity_pairs"], substream(cfg["seed"], f"final_test/stage41/{scale:g}")),
               "median_nn_to_train_m": (published["median_nn_to_train_m"] if reference else float(np.median(nearest_neighbour_distance(x, d["parts"]["train"])))),
               "nearest_neighbour_note": ("fixed sealed record; paper package excludes training flights"
                                           if reference else "recomputed against the installed training split"),
               "runway_assignment": counts(assignments[scale])}
        if reference:
            check({k: v for k, v in row.items() if k != "nearest_neighbour_note"}, published, f"scale {scale}")
        # Validation is additional context; the test comparisons above retain
        # the saved 128x128 recorded-extent diagnostic, not the Stage 1 grid.
        row["occupancy_vs_validation_18c"] = occupancy_difference(x, ref18c["val"])
        row["occupancy_vs_all_validation"] = occupancy_difference(x, d["parts"]["val"])
        rows.append(row)
        print(f"scale {scale:3}: passage {row['ordered_passage']*100:.1f}%, endpoint {row['endpoint_compliance']*100:.1f}%, time {row['time']['monotonic_flight_rate']*100:.1f}%", flush=True)

    before, after = assignments[0] == "18C", assignments[800] == "18C"
    transition = {"to_18c": int((~before & after).sum()), "retained_18c": int((before & after).sum()), "lost_18c": int((before & ~after).sum())}
    if reference:
        check(transition, {"to_18c": 2693, "retained_18c": 666, "lost_18c": 5}, "paired transition")
        er = expected["recorded_test_reference"]
        check(recorded["test"]["18C"]["ordered_passage"], er["18C_ordered_passage"], "recorded 18C passage")
        check(recorded["test"]["18C"]["endpoint_compliance"], er["18C_endpoint_compliance"], "recorded 18C endpoint")
        check(recorded["test"]["runway_assignment"], er["runway_assignment"], "recorded assignments")

    motion_pops = {f"recorded {name}": as_the_model_sees_it(d["parts"][part], d["scaler"])
                   for name, part in (("validation", "val"), ("test", "test"))}
    motion_pops.update({("unguided" if s == 0 else f"guided s_g={s}"): x for s, x in samples.items()})
    summaries, pooled = {}, {}
    for name, x in motion_pops.items():
        summaries[name] = motion_summary(x)
        if not a.no_figure:
            flights = resample_1hz(x)
            pooled[name] = {"smoothed": kinematics_1hz(flights, True), "raw": kinematics_1hz(flights, False)}
    if not a.no_figure:
        from model.plotting import motion_figure
        from model.runway_plotting import runway_figure
        runway_figure(samples, d["parts"]["test"], rows, recorded["test"]["all"], geometry, out, reference)
        colours = ["#8a8a8a", "#3c3c3c", "#1f6fb4", "#75bba7", "#359c85", "#007d66"]
        motion_figure(summaries, pooled, out, "eham", reference_mode=reference,
                      series=tuple(zip(motion_pops, colours)), stem="runway_motion")
    table = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule", r"Guidance scale $s_g$ & 0 & 100 & 300 & 800 \\", r"\midrule"]
    for label, key in (("Ordered passage", "ordered_passage"), ("Endpoint compliance", "endpoint_compliance")):
        table.append(label + r" (\%) & " + " & ".join(f"{row[key]*100:.1f}" for row in rows) + r" \\")
    table += [r"\bottomrule", r"\end{tabular}"]
    C.new_output(out / "runway_sweep_table.tex").write_text("\n".join(table)+"\n")
    doc = dict(stage="3_runway_guidance", is_the_paper_result=reference,
               sample_sha256=hashes, conditions=rows, recorded=recorded,
               paired_transition=transition, motion=summaries,
               reference_checks={"numeric_values": checked, "max_absolute_difference": max_difference, "failures": failures},
               interpretation="Occupancy is a descriptive population comparison, not a pass/fail test. Nearest threshold has no distance cutoff and is not landing success.",
               definitions="Loss: 250 m circular gates in final-30 windows. Passage score: ordered samples in +/-250 m along, +/-50 m across rectangles, using all stored points. Endpoint is separate.")
    C.new_output(out / "runway_evaluation.json").write_text(json.dumps(doc, indent=2)+"\n")
    if failures:
        raise SystemExit("Reference mismatches:\n" + "\n".join(failures))
    print(f"Saved {out.name}; {checked} reference values checked; maximum difference {max_difference:g}", flush=True)


if __name__ == "__main__":
    main()
