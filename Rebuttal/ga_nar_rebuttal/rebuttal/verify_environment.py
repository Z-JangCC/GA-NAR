"""Record the current audit environment against a pinned direct-dependency set."""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import platform
import sys
from pathlib import Path

from packaging.requirements import Requirement


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_versions(path: Path) -> dict[str, str]:
    versions = {}
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("-e "):
            continue
        requirement = Requirement(line)
        exact = [item for item in requirement.specifier if item.operator == "=="]
        if len(exact) != 1:
            raise ValueError(f"requirement lacks a single exact pin: {line}")
        versions[requirement.name.lower().replace("_", "-")] = exact[0].version
    return versions


def audit(requirements: Path, archive_lock: Path) -> dict:
    requirements, archive_lock = requirements.resolve(), archive_lock.resolve()
    pins = parse_versions(requirements)
    archive_pins = parse_versions(archive_lock)
    installed = {}
    mismatches = {}
    archive_differences = {}
    for name, expected in sorted(pins.items()):
        try:
            current = metadata.version(name)
        except metadata.PackageNotFoundError:
            current = None
        installed[name] = current
        if current != expected:
            mismatches[name] = {"expected": expected, "installed": current}
        archived = archive_pins.get(name)
        if archived is not None and archived != expected:
            archive_differences[name] = {"current_audit_pin": expected,
                                         "archived_release_pin": archived}
    import torch
    return {"status": "CURRENT_AUDIT_ENV_MATCHES_DIRECT_PINS" if not mismatches else
                      "CURRENT_AUDIT_ENV_MISMATCH",
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "torch_cuda_runtime": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "direct_requirement_count": len(pins),
            "direct_requirements": pins,
            "installed_versions": installed,
            "current_pin_mismatches": mismatches,
            "archived_release_differences": archive_differences,
            "requirements_sha256": sha(requirements),
            "archived_lock_sha256": sha(archive_lock),
            "archived_lock_name": archive_lock.name,
            "scope": "Direct dependency pins for the current audit only. The archived release lock records a different environment; neither file is a proof of historical training environment identity."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requirements", type=Path, required=True)
    parser.add_argument("--archive-lock", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.requirements, args.archive_lock)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "python_version", "torch_cuda_runtime",
        "direct_requirement_count", "current_pin_mismatches",
        "archived_release_differences")}, indent=2))


if __name__ == "__main__":
    main()
