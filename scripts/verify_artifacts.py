#!/usr/bin/env python3
"""Verify downloaded data and fixed paper artifacts before running the code.

The payload files are intentionally excluded from Git. Their immutable hashes
live in the two version-controlled manifests. This script has no third-party
dependencies, so it can be run immediately after an archive is extracted.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(manifest_path: Path, payload_root: Path, label: str) -> int:
    manifest = json.loads(manifest_path.read_text())
    failures: list[str] = []
    for entry in manifest["files"]:
        path = payload_root / entry["path"]
        if not path.is_file():
            failures.append(f"missing: {path.relative_to(ROOT)}")
            continue
        if path.stat().st_size != entry["bytes"]:
            failures.append(f"wrong size: {path.relative_to(ROOT)}")
            continue
        if sha256(path) != entry["sha256"]:
            failures.append(f"wrong SHA-256: {path.relative_to(ROOT)}")
    if failures:
        print(f"{label}: FAILED")
        print("\n".join(f"  {failure}" for failure in failures))
        return len(failures)
    print(f"{label}: verified {len(manifest['files'])} files")
    return 0


def main() -> int:
    failures = 0
    failures += verify(ROOT / "data/manifest.json", ROOT / "data", "Prepared data")
    failures += verify(ROOT / "reference_manifest.json", ROOT / "reference",
                       "Paper artifacts")
    if failures:
        print("\nInstall the complete artifacts before running tests or reproduction.")
        return 1
    print("\nAll required artifacts are intact.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
