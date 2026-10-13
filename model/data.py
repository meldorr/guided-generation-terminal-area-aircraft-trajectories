"""Loading the prepared trajectories, by split, in physical or model space.

The prepared arrays carry ``label``, ``holding`` and friends. The
unconditional prior must not see any of them, so :func:`load` returns
trajectories keyed by split part and nothing else; a stage that legitimately
needs a label reads it from the prepared file itself.

Splits are joined by flight identifier, never by row position. The prepared
file and the split file happen to share a row order today, and a file re-saved
in another order would silently reassign every flight if we relied on that.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .scaler import Scaler

PARTS = ("train", "val", "test")


def paths(cfg: dict, airport: str, root: Path) -> dict:
    d = cfg["data"]
    base = root / d["root"]
    return {k: base / d[k].format(airport=airport)
            for k in ("prepared", "split", "scaler")}


def load(cfg: dict, airport: str, root: Path, parts=("train", "val"),
         with_labels: bool = False) -> dict:
    """Physical-space trajectories per part, plus the scaler.

    ``test`` is loaded only if it is asked for, so a stage with no business
    looking at it cannot open it by forgetting to exclude it.

    ``with_labels`` additionally returns the operational label and curated
    holding status per flight.
    The unconditional prior must never see it, so it is off by default and the
    holding stage has to ask.
    """
    for part in parts:
        if part not in PARTS:
            raise KeyError(f"unknown part {part!r}; expected {PARTS}")

    p = paths(cfg, airport, root)
    z = np.load(p["prepared"], allow_pickle=True)
    s = np.load(p["split"], allow_pickle=True)
    scaler = Scaler.read(p["scaler"])

    fid = np.asarray(z["flight_id"]).astype(str)
    X = np.asarray(z["X"], np.float64)
    order = {f: i for i, f in enumerate(fid)}

    split_fid = s["flight_id"].astype(str)
    split_part = s["split"].astype(str)
    missing = [f for f in split_fid if f not in order]
    if missing:
        raise AssertionError(
            f"{len(missing)} split flights are not in the prepared array "
            f"(e.g. {missing[:3]}); the split and the data have drifted apart")

    out = {"airport": airport, "scaler": scaler, "paths": p,
           "prepared_meta": json.loads(str(z["meta_json"])),
           "parts": {}, "flight_ids": {}}
    if with_labels:
        status = np.asarray(z["holding_status"]).astype(str)
        known = np.asarray(z["holding_known"], bool)
        labels = np.asarray(z["label"]).astype(str)
        out["labels"], out["holding"], out["holding_known"] = {}, {}, {}

    for part in parts:
        ids = split_fid[split_part == part]
        idx = np.array([order[f] for f in ids])
        out["parts"][part] = X[idx]
        out["flight_ids"][part] = ids
        if with_labels:
            out["labels"][part] = labels[idx]
            out["holding"][part] = status[idx] == "holding"
            out["holding_known"][part] = known[idx]
    return out


def to_model_space(X: np.ndarray, scaler: Scaler) -> np.ndarray:
    """(N, T, C) physical -> (N, C, T) scaled, which is what the network wants."""
    return np.ascontiguousarray(scaler.transform(X).transpose(0, 2, 1))


def to_physical(X_ct: np.ndarray, scaler: Scaler) -> np.ndarray:
    """(N, C, T) scaled -> (N, T, C) physical."""
    return scaler.inverse(np.asarray(X_ct).transpose(0, 2, 1))


def as_the_model_sees_it(X: np.ndarray, scaler: Scaler) -> np.ndarray:
    """Recorded trajectories after a float32 scale and unscale round trip.

    The motion analysis measures recorded traffic the way the training
    pipeline represents it: scaled to float32, then returned to physical
    units. That loses a little precision -- about one part in 3e7 -- and the
    existing analysis carries that loss, so reproducing its numbers means
    reproducing the round trip rather than reading the prepared array
    straight.

    The histogram table is different: those analyses read the prepared array
    directly in float64, and they reproduce exactly that way. Two analyses,
    two conventions; each is checked against its own record rather than one
    being imposed on both.
    """
    return scaler.inverse(scaler.transform(X)).astype(np.float64)


def load_paper_evaluation(cfg: dict, airport: str, root: Path,
                          with_labels: bool = False) -> dict:
    """Load the compact val/test reference shipped with paper artifacts.

    It is enough for the fixed-sample paper figures and distributions.  It is
    intentionally not a substitute for ``load(..., parts=("train", ...))``:
    it carries no training flights, so it cannot be used for training or to
    recompute nearest-neighbour distances to the training set.
    """
    manifest_path = root / "paper_evaluation_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} is missing. Install the version-2 paper-artifacts package.")
    manifest = json.loads(manifest_path.read_text())
    bad = []
    for entry in manifest["files"]:
        candidate = root / manifest["payload_root"] / entry["path"]
        if not candidate.is_file() or candidate.stat().st_size != entry["bytes"]:
            bad.append(entry["path"])
            continue
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if digest != entry["sha256"]:
            bad.append(entry["path"])
    if bad:
        raise ValueError(
            "paper evaluation references do not match paper_evaluation_manifest.json: "
            + ", ".join(bad))

    base = root / cfg["reference"]["root"] / "evaluation"
    path = base / f"{airport}_val_test.npz"
    metric_path = base / f"metric_space_{airport}.npz"
    scaler_path = base / f"scaler_{airport}.json"
    missing = [p for p in (path, metric_path, scaler_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "paper evaluation references are missing: "
            + ", ".join(str(p.relative_to(root)) for p in missing)
            + ". Install the paper-artifacts package, or install the full "
              "airport data to run a complete audit.")
    z = np.load(path, allow_pickle=True)
    out = {"airport": airport, "scaler": Scaler.read(scaler_path),
           "paths": {"evaluation": path, "metric_space": metric_path,
                     "scaler": scaler_path},
           "prepared_meta": json.loads(str(z["meta_json"])),
           "parts": {part: np.asarray(z[f"{part}_X"], np.float64)
                     for part in ("val", "test")},
           "flight_ids": {part: np.asarray(z[f"{part}_flight_id"]).astype(str)
                          for part in ("val", "test")}}
    if with_labels:
        required = ("holding_status", "holding_known")
        absent = [name for name in required if f"val_{name}" not in z.files]
        if absent:
            raise KeyError(f"paper evaluation subset has no labels: {absent}")
        out["holding"] = {part: np.asarray(z[f"{part}_holding_status"]).astype(str) == "holding"
                          for part in ("val", "test")}
        out["holding_known"] = {part: np.asarray(z[f"{part}_holding_known"], bool)
                                for part in ("val", "test")}
    out["labels"] = {part: np.asarray(z[f"{part}_label"]).astype(str)
                     for part in ("val", "test")}
    return out
