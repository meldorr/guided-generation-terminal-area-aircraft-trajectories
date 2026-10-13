#!/usr/bin/env python3
"""Inspect and safely install the released 4TU artifact archives.

Examples
--------
python scripts/artifacts.py status
python scripts/artifacts.py install /downloads/eham-prepared-v1-4tu.zip
python scripts/artifacts.py install /downloads/paper-reproduction-artifacts-v2-4tu.zip

The installer verifies an archive before copying anything into the checkout.
It never overwrites a different local file.  It accepts local archive paths so
the final 4TU download URLs can be added later without making the release
depend on a private draft link.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import stat
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_manifest(manifest_path: Path, payload_root: Path) -> tuple[list[str], list[str]]:
    if not manifest_path.is_file():
        return [], [f"missing manifest {manifest_path.relative_to(ROOT)}"]
    manifest = json.loads(manifest_path.read_text())
    missing, invalid = [], []
    for entry in manifest["files"]:
        path = payload_root / entry["path"]
        if not path.is_file():
            missing.append(str(path.relative_to(ROOT)))
        elif path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            invalid.append(str(path.relative_to(ROOT)))
    return missing, invalid


def line(label: str, complete: bool, missing: list[str], invalid: list[str], what: str) -> bool:
    state = "READY" if complete else "MISSING OR INVALID"
    print(f"{label:<25} {state:<18} {what}")
    if missing:
        print("  missing: " + ", ".join(missing[:4]) + (" …" if len(missing) > 4 else ""))
    if invalid:
        print("  invalid: " + ", ".join(invalid[:4]) + (" …" if len(invalid) > 4 else ""))
    return complete


def status() -> int:
    """Report precisely which actions the installed artifacts enable."""
    # Split the data manifest by airport so one install can be useful without
    # pretending that both airport records have arrived.
    data_manifest = json.loads((ROOT / "data/manifest.json").read_text())
    by_airport = {"eham": [], "lszh": []}
    for entry in data_manifest["files"]:
        for airport in by_airport:
            if entry["path"].startswith(f"{airport}/"):
                by_airport[airport].append(entry)

    states = {}
    for airport, entries in by_airport.items():
        missing, invalid = [], []
        for entry in entries:
            p = ROOT / "data" / entry["path"]
            if not p.is_file():
                missing.append(str(p.relative_to(ROOT)))
            elif p.stat().st_size != entry["bytes"] or sha256(p) != entry["sha256"]:
                invalid.append(str(p.relative_to(ROOT)))
        states[airport] = line(f"Full {airport.upper()} data", not missing and not invalid,
                               missing, invalid, "train and independently audit that airport")

    ref_missing, ref_bad = verify_manifest(ROOT / "reference_manifest.json", ROOT / "reference")
    references = line("Fixed models and samples", not ref_missing and not ref_bad,
                      ref_missing, ref_bad, "use the original checkpoints and fixed samples")

    eval_manifest = ROOT / "paper_evaluation_manifest.json"
    eval_missing, eval_bad = verify_manifest(eval_manifest, ROOT / "reference")
    evaluation = line("Paper evaluation references", not eval_missing and not eval_bad,
                      eval_missing, eval_bad,
                      "rebuild paper figures and tables from fixed samples")

    print("\nAvailable commands")
    if references and evaluation:
        print("  reproduce: READY — ./run.sh local reproduce")
    else:
        print("  reproduce: needs the paper-artifacts archive")
    if states["eham"] and states["lszh"]:
        print("  train / full audit: READY — ./run.sh local train --name my-run")
    else:
        print("  train / full audit: needs both prepared-data archives")
    return 0


def safe_extract(archive: Path, target: Path) -> Path:
    """Extract one regular-file ZIP under target after rejecting unsafe paths."""
    with zipfile.ZipFile(archive) as zf:
        names = [i.filename for i in zf.infolist() if not i.is_dir()]
        if not names:
            raise ValueError("archive has no files")
        roots = {Path(name).parts[0] for name in names if Path(name).parts}
        if len(roots) != 1:
            raise ValueError("archive must have exactly one top-level directory")
        seen = set()
        for info in zf.infolist():
            path = Path(info.filename)
            if path.is_absolute() or ".." in path.parts or not path.parts:
                raise ValueError(f"unsafe archive member: {info.filename!r}")
            if info.filename in seen:
                raise ValueError(f"duplicate archive member: {info.filename!r}")
            seen.add(info.filename)
            mode = info.external_attr >> 16
            if mode and not info.is_dir() and not stat.S_ISREG(mode):
                raise ValueError(f"non-regular archive member: {info.filename!r}")
        zf.extractall(target)
    return target / next(iter(roots))


def verify_sums(package: Path) -> None:
    sums = package / "SHA256SUMS"
    if not sums.is_file():
        raise ValueError("archive has no SHA256SUMS")
    for row in sums.read_text().splitlines():
        if not row.strip():
            continue
        try:
            expected, relative = row.split(maxsplit=1)
        except ValueError as exc:
            raise ValueError(f"bad checksum row: {row!r}") from exc
        path = package / relative.strip().lstrip("*")
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"checksum failed: {relative}")


def install(archives: list[Path]) -> int:
    """Verify each archive before safely copying data/reference payload files."""
    for archive in archives:
        archive = archive.resolve()
        if not archive.is_file():
            raise SystemExit(f"archive not found: {archive}")
        with tempfile.TemporaryDirectory(prefix="guided-generation-artifacts-") as temp:
            package = safe_extract(archive, Path(temp))
            verify_sums(package)
            manifest = package / "manifest.json"
            if not manifest.is_file():
                raise SystemExit(f"{archive.name}: no package manifest")
            have_data = (package / "data").is_dir()
            have_reference = (package / "reference").is_dir()
            if have_data == have_reference:
                raise SystemExit(f"{archive.name}: expected exactly one payload directory (data or reference)")
            source = package / ("data" if have_data else "reference")
            destination = ROOT / source.name
            copied, kept = 0, 0
            for item in sorted(p for p in source.rglob("*") if p.is_file()):
                relative = item.relative_to(source)
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    if sha256(target) != sha256(item):
                        raise SystemExit(
                            f"refusing to replace a different file: {target.relative_to(ROOT)}\n"
                            "Move it away or choose a clean checkout; this installer never overwrites artifacts.")
                    kept += 1
                else:
                    shutil.copy2(item, target)
                    copied += 1
            print(f"{archive.name}: verified; copied {copied}, already present {kept}")
    return status()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    command.add_parser("status", help="show what is installed and runnable")
    add = command.add_parser("install", help="verify and install local 4TU ZIP downloads")
    add.add_argument("archives", nargs="+", type=Path)
    args = parser.parse_args()
    return status() if args.command == "status" else install(args.archives)


if __name__ == "__main__":
    raise SystemExit(main())
