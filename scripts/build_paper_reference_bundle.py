#!/usr/bin/env python3
"""Build the private staging archive for the paper-reproduction 4TU record.

This is a release-maintainer tool.  It is deliberately not part of the normal
user workflow: it reads the complete prepared datasets available in a trusted
checkout and writes an *ignored* directory below ``release/``.  The public
repository later gets only the accompanying manifests and installer.

The archive contains the existing fixed checkpoints and generated samples plus
the compact recorded validation/test subsets needed to render the paper's
data-driven figures.  It intentionally does not copy the training split.
Full retraining and an independent nearest-neighbour audit still require the
two airport-specific prepared-data records.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from model import config as C
from model.metrics import MetricSpace


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def copy(source: Path, destination: Path) -> dict:
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    return {"path": str(destination.relative_to(ROOT)), "bytes": destination.stat().st_size,
            "sha256": sha256(destination)}


def split_indices(prepared: np.lib.npyio.NpzFile, split: np.lib.npyio.NpzFile,
                  part: str) -> np.ndarray:
    order = {f: i for i, f in enumerate(prepared["flight_id"].astype(str))}
    ids = split["flight_id"].astype(str)[split["split"].astype(str) == part]
    return np.asarray([order[f] for f in ids], dtype=np.int64)


def save_subset(cfg: dict, airport: str, output: Path) -> dict:
    """Write precisely the recorded val/test fields used by paper figures."""
    paths = ROOT / cfg["data"]["root"] / airport
    prepared_path = paths / f"{airport}.npz"
    split_path = paths / f"split_{airport}.npz"
    prepared = np.load(prepared_path, allow_pickle=True)
    split = np.load(split_path, allow_pickle=True)
    val, test = (split_indices(prepared, split, part) for part in ("val", "test"))

    fields = {
        "X": np.asarray(prepared["X"], dtype=np.float32),
        "flight_id": np.asarray(prepared["flight_id"]),
        "label": np.asarray(prepared["label"]),
    }
    # The LSZH evaluator needs the manually curated status.  Storing these
    # fields for both airports keeps the subset format uniform and makes
    # provenance inspection straightforward.
    for name in ("holding", "holding_status", "holding_known"):
        if name in prepared.files:
            fields[name] = np.asarray(prepared[name])

    arrays = {f"val_{name}": value[val] for name, value in fields.items()}
    arrays.update({f"test_{name}": value[test] for name, value in fields.items()})
    arrays["meta_json"] = np.asarray(str(prepared["meta_json"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)

    return {
        "airport": airport,
        "source_prepared_sha256": sha256(prepared_path),
        "source_split_sha256": sha256(split_path),
        "val_flights": int(len(val)),
        "test_flights": int(len(test)),
        "fields": sorted(fields),
        "path": str(output.relative_to(ROOT)),
        "bytes": output.stat().st_size,
        "sha256": sha256(output),
    }


def save_metric_space(cfg: dict, airport: str, output: Path) -> dict:
    """Freeze training-derived bin edges without redistributing train flights."""
    base = ROOT / cfg["data"]["root"] / airport
    prepared = np.load(base / f"{airport}.npz", allow_pickle=True)
    split = np.load(base / f"split_{airport}.npz", allow_pickle=True)
    train = np.asarray(prepared["X"], np.float64)[split_indices(prepared, split, "train")]
    ev = cfg["evaluation"]
    space = MetricSpace(train, ev["occupancy_bins"], ev["hist_bins"],
                        tuple(ev["edge_percentiles"]), ev["edge_pad_fraction"])
    arrays = {
        "x_edges": space.x_edges, "y_edges": space.y_edges,
        "start_x_edges": space.start_x_edges, "start_y_edges": space.start_y_edges,
        "z_edges": space.z_edges, "duration_edges": space.duration_edges,
    }
    arrays.update({f"kin_{name}": edges for name, edges in space.kin_edges.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **arrays)
    return {"airport": airport, "source": "training split only; bin edges, not flights",
            "path": str(output.relative_to(ROOT)), "bytes": output.stat().st_size,
            "sha256": sha256(output), "summary": space.summary()}


def sums(root: Path) -> None:
    entries = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        entries.append(f"{sha256(path)}  {path.relative_to(root)}")
    (root / "SHA256SUMS").write_text("\n".join(entries) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path,
                    default=ROOT / "release" / "4tu-paper-reproduction-artifacts-v2")
    args = ap.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise SystemExit(f"refusing to replace existing staging directory: {output}")

    cfg, _ = C.load()
    # All 17 fixed paper files must exist and be intact before they are copied.
    C.verify_reference(cfg, ROOT)
    output.mkdir(parents=True)
    payload = output / "reference"
    shutil.copytree(ROOT / "reference", payload)

    evaluation = payload / "evaluation"
    subsets = [save_subset(cfg, airport, evaluation / f"{airport}_val_test.npz")
               for airport in cfg["airports"]]
    spaces = [save_metric_space(cfg, airport, evaluation / f"metric_space_{airport}.npz")
              for airport in cfg["airports"]]
    scalers = [copy(ROOT / "data" / airport / f"scaler_{airport}.json",
                    evaluation / f"scaler_{airport}.json")
               for airport in cfg["airports"]]

    evaluation_files = []
    for path in sorted(evaluation.glob("*")):
        if path.is_file():
            evaluation_files.append({"path": str(path.relative_to(payload)),
                                     "bytes": path.stat().st_size,
                                     "sha256": sha256(path)})
    evaluation_manifest = {
        "description": (
            "Compact recorded validation/test subsets and frozen training-derived "
            "histogram edges for paper reproduction. The training split is not included."),
        "version": 2,
        "payload_root": "reference",
        "files": evaluation_files,
        "subsets": [{k: v for k, v in row.items() if k not in {"path", "bytes", "sha256"}}
                    for row in subsets],
        "metric_spaces": [{k: v for k, v in row.items() if k not in {"path", "bytes", "sha256"}}
                          for row in spaces],
        "full_audit_requires": ["prepared EHAM 4TU record", "prepared LSZH 4TU record"],
    }
    # This same compact manifest is kept in Git and in the archive.  The
    # in-payload copy travels with ``reference/`` after installation.
    payload_manifest = payload / "evaluation_manifest.json"
    payload_manifest.write_text(json.dumps(evaluation_manifest, indent=2) + "\n")
    (output / "paper_evaluation_manifest.json").write_text(
        payload_manifest.read_text())
    (output / "README.md").write_text("""# Paper Reproduction Artifacts

This version contains the fixed trained models and fixed generated samples used
in the paper, plus compact **recorded validation and test subsets** for EHAM
and LSZH. It can recreate the reported paper tables and data-driven figures
without downloading the full training splits.

The archive does **not** contain the training split. Full retraining and a
fresh nearest-neighbour audit require the separate prepared EHAM and LSZH data
records. The frozen metric-space files retain only histogram edges calculated
from those training splits; they do not contain training trajectories.

Place `reference/` in the root of the companion GitHub repository. Verify the
archive with `sha256sum -c SHA256SUMS` before use.

## Licence and source data

EHAM-derived material remains subject to CC BY-NC-SA 3.0 Unported and its
required attribution: Olive, Basora and Sun, *Arrival trajectories at five
major European airports*, https://doi.org/10.4121/20411868.v1. LSZH source
data are CC0 1.0 from the Krauth et al. Code Ocean capsule,
https://doi.org/10.24433/CO.0357574.v1. The archive uses CC BY-NC-SA 3.0 as a
conservative common release condition; these source notices remain in force.
""")
    (output / "NOTICE.md").write_text("""# Licence and attribution notice

This archive includes fixed trained models, generated samples, and compact
recorded validation/test subsets. It is a reproduction package for the paper;
it does not claim collection or ownership of the underlying observations.

EHAM material derives from Olive, Basora and Sun (2022), *Arrival trajectories
at five major European airports*, https://doi.org/10.4121/20411868.v1, under
CC BY-NC-SA 3.0 Unported. LSZH source data derive from the Code Ocean capsule
by Krauth, Lafage and Olive, https://doi.org/10.24433/CO.0357574.v1, under
CC0 1.0. This combined archive is released under CC BY-NC-SA 3.0 Unported as
a conservative common condition. It is not endorsed by the source authors.
""")
    (output / "manifest.json").write_text(json.dumps({
        "title": "Reproduction Artifacts for Guided Generation of Terminal-Area Aircraft Trajectories",
        "version": "2", "licence": "CC BY-NC-SA 3.0 Unported",
        "payload_root": "reference", "recorded_trajectory_data_included": True,
        "recorded_data_scope": "EHAM and LSZH validation/test subsets only; no training split",
        "paper_evaluation_manifest": "paper_evaluation_manifest.json",
        "checksums": "SHA256SUMS",
    }, indent=2) + "\n")
    # Keep the existing reference checksum list in the payload so the public
    # repository can continue to verify the original 17 files independently.
    shutil.copy2(ROOT / "reference_manifest.json", output / "reference_manifest.json")
    sums(output)
    print(f"built {output}")
    print("verify with: (cd " + str(output) + " && sha256sum -c SHA256SUMS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
