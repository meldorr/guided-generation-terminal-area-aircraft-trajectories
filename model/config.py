"""Loading the two configuration files and resolving run directories.

``configs/paper.yaml`` holds the scientific settings and is fixed.
``configs/machine.yaml`` holds device and batching choices for new runs.
These can affect fresh numerical results, never the fixed reference payload.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(paper="configs/paper.yaml", machine="configs/machine.yaml",
         root: Path = ROOT) -> tuple[dict, dict]:
    return (yaml.safe_load((root / paper).read_text()),
            yaml.safe_load((root / machine).read_text()))


def sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def device_for(machine: dict) -> str:
    """Resolve ``auto`` against what is actually available."""
    want = machine.get("device", "auto")
    if want != "auto":
        return want
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


#: A run name is a single directory name, not a path. Anything else could
#: place outputs outside runs/ -- an absolute path ignores the root entirely,
#: and "../reference" would land on the files a run must never write to.
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def check_run_name(name: str) -> str:
    """Accept a plain directory name; refuse anything that could escape runs/."""
    if not RUN_NAME.fullmatch(name or ""):
        raise SystemExit(
            f"invalid run name {name!r}. Use letters, digits, dot, dash or "
            "underscore, starting with a letter or digit, at most 64 "
            "characters. A run name is a directory name, not a path.")
    if name in (".", "..") or "/" in name or "\\" in name:
        raise SystemExit(f"invalid run name {name!r}: it must not be a path")
    return name


def run_dir(cfg: dict, name: str, root: Path = ROOT) -> Path:
    """The directory for a named run, resolved and checked to be inside runs/."""
    runs = (root / cfg["runs_root"]).resolve()
    out = (runs / check_run_name(name)).resolve()
    if out.parent != runs:
        raise SystemExit(f"{out} is not directly inside {runs}")
    return out


def stage_dir(cfg: dict, name: str, root: Path = ROOT) -> Path:
    """A named run's directory, created if new and reused if it exists.

    One named run holds the outputs of successive stages -- training, then
    generation, then evaluation -- so the directory itself may already be
    there. What must never happen is one stage overwriting another's results,
    and each stage checks its own output files before writing them.
    """
    out = run_dir(cfg, name, root)
    out.mkdir(parents=True, exist_ok=True)
    return out


def new_output(path: Path) -> Path:
    """Refuse to overwrite an existing result file."""
    if path.exists():
        raise SystemExit(
            f"{path} already exists. Results are never overwritten: use a "
            "different run name, or remove that file yourself if you meant to "
            "discard it.")
    return path


def verify_reference(cfg: dict, root: Path = ROOT) -> dict:
    """Check the reference payload against the manifest that is kept in Git.

    Called before anything reads a reference checkpoint or sample set. The
    payload lives outside Git, so its hashes are the only evidence that a copy
    or a download produced the files the paper actually used.
    """
    manifest_path = root / cfg["reference"]["manifest"]
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} is missing")
    manifest = json.loads(manifest_path.read_text())
    payload = root / cfg["reference"]["root"]

    missing, wrong = [], []
    for entry in manifest["files"]:
        p = payload / entry["path"]
        if not p.is_file():
            missing.append(entry["path"])
        elif sha256(p) != entry["sha256"]:
            wrong.append(entry["path"])
    if missing or wrong:
        raise SystemExit(
            "the reference payload does not match reference_manifest.json.\n"
            + (f"  missing: {', '.join(missing)}\n" if missing else "")
            + (f"  wrong hash: {', '.join(wrong)}\n" if wrong else "")
            + "  Refusing to use it. The paper's files are not in Git; see "
              "README.md.")
    return manifest


def reference_path(cfg: dict, key: str, airport: str, root: Path = ROOT,
                   verified: bool = True) -> Path:
    """A file under ``reference/``, which is read-only to every run."""
    if verified:
        verify_reference(cfg, root)
    p = root / cfg["reference"]["root"] / cfg["reference"][key].format(airport=airport)
    if not p.is_file():
        raise FileNotFoundError(
            f"{p} is missing. The paper's reference checkpoints and samples "
            "are not in Git; see README.md.")
    return p
