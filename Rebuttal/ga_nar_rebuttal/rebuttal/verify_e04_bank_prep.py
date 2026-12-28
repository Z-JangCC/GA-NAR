"""Verify the exploratory E04-R train-only center-bank preparation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(out: Path) -> dict:
    out = out.resolve()
    summary = json.loads((out / "summary.json").read_text())
    if (summary["status"] != "BANK_PREP_ONLY_GATE_FAILED_NOT_MODEL_RESULT" or
            summary["bank_count"] != 9 or summary["model_training_started"]):
        raise ValueError("E04-R bank preparation summary is incomplete")
    for record in summary["records"]:
        bank_dir = out / record["system"] / str(record["bank_seed"])
        bank = bank_dir / "bank.npz"
        manifest = json.loads((bank_dir / "manifest.json").read_text())
        if (manifest != record or record["bank_sha256"] != sha(bank) or
                record["status"] != "BANK_PREP_ONLY_GATE_FAILED_NOT_MODEL_RESULT" or
                record["center_indices_train_only"] is not True or
                record["model_training_started"] is not False or
                record["mse_result"] is not False or record["overlap_result"] is not False):
            raise ValueError(f"invalid E04-R bank preparation record: {bank_dir}")
    return {"status": "PASS_9_TRAIN_ONLY_E04_R_BANK_PREP_ARTIFACTS",
            "banks": 9, "systems": 3, "bank_seeds": [101, 202, 303],
            "model_training_started": False, "model_level_result": False,
            "summary_sha256": sha(out / "summary.json"),
            "scope": "Independent train-only center index banks prepared. No geometry responses, projector overlap, MSE, residual or model training was performed."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.runs / "E04_R_EXPLORATORY_BANK_PREP")
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
