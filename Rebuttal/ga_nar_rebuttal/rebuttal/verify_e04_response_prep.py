"""Verify exploratory E04-R response-bank preparation artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    summary = json.loads((root / "response_summary.json").read_text())
    if (summary["status"] != "RESPONSE_BANK_PREP_ONLY_GATE_FAILED_NOT_MODEL_RESULT" or
            summary["response_banks"] != 9 or not summary["all_response_valid"] or
            summary["model_training_started"] or summary["model_level_result"]):
        raise ValueError("E04-R response summary is incomplete")
    records = []
    for item in summary["records"]:
        bank_dir = root / item["system"] / str(item["bank_seed"])
        response = bank_dir / "response_bank.npz"
        manifest = json.loads((bank_dir / "response_manifest.json").read_text())
        with np.load(response, allow_pickle=False) as data:
            scores, valid = data["scores"], data["valid"]
            directions, hutch = data["directions"], data["hutchinson"]
        if (manifest != item or item["response_bank_sha256"] != sha(response) or
                scores.shape != (item["center_count"], 4, 8) or
                valid.shape != scores.shape or not valid.all() or
                not np.isfinite(scores).all() or directions.shape != (item["center_count"], 8, directions.shape[-1]) or
                hutch.shape != directions.shape or item["model_training_started"] or
                item["model_level_result"]):
            raise ValueError(f"invalid E04-R response bank: {bank_dir}")
        records.append({"system": item["system"], "bank_seed": item["bank_seed"],
                        "center_count": item["center_count"],
                        "response_bank_sha256": item["response_bank_sha256"],
                        "all_response_valid": True})
    result = {"status": "PASS_9_E04_R_RESPONSE_BANK_PREP_ARTIFACTS",
              "response_banks": len(records), "systems": 3,
              "bank_seeds": [101, 202, 303], "model_training_started": False,
              "model_level_result": False, "records": records,
              "summary_sha256": sha(root / "response_summary.json"),
              "scope": "All nine train-only response banks are hash/shape/finite verified. No model MSE, residual, projector overlap or stability result is claimed."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root, args.out)
    print(json.dumps({key: result[key] for key in (
        "status", "response_banks", "systems", "bank_seeds",
        "model_training_started", "model_level_result")}, indent=2))


if __name__ == "__main__":
    main()
