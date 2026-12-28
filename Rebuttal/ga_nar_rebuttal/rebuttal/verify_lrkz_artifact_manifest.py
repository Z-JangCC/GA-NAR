"""Verify every file and SHA-256 entry in the LrKz artifact manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    manifest_path = root / "LRKZ_ARTIFACT_MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "LRKZ_ARTIFACT_MANIFEST_AUTHOR_REVIEW_ONLY":
        raise ValueError("unexpected manifest status")
    if manifest["missing"] or manifest["submission_or_publication"]:
        raise ValueError("manifest contains missing files or publication authorization")
    checked = []
    for key, entry in manifest["files"].items():
        path = Path(entry["path"])
        if not path.is_file():
            raise FileNotFoundError(f"{key}: {path}")
        actual = sha(path)
        if actual != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"hash or size mismatch: {key}: {path}")
        checked.append(key)
    required = {"plan", "submitted_pdf", "source_inventory", "table_lineage",
                "q1_reconciliation", "q2_inference_replay", "q3_selection_audit",
                "q4_random_training_verification", "response_draft", "final_audit"}
    if len(checked) != len(set(checked)) or not required.issubset(checked):
        raise ValueError("manifest is missing required LrKz evidence keys")
    return {"status": "PASS_LRKZ_ARTIFACT_MANIFEST_HASHES", "files": len(checked),
            "manifest_sha256": sha(manifest_path), "keys": sorted(checked)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "files": result["files"]}, indent=2))


if __name__ == "__main__":
    main()
