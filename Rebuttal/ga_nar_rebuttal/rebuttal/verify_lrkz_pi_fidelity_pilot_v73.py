"""Verify every matched V73 development checkpoint and source hash."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def verify(root: Path, output: Path) -> dict:
    config_path = root / "configs/lrkz_pi_fidelity_pilot_v73.json"
    config = json.loads(config_path.read_text())
    run_root = root / "rebuttal_runs/LRKZ_PI_FIDELITY_PILOT_V73"
    launch_path = run_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (config["protocol_id"] != "LRKZ_EQUAL_ARM_PI_FIDELITY_FINETUNE_PILOT_V73" or
            launch["passed_jobs"] != 9 or launch["failed_jobs"] or
            not config["development_only"] or config["test_or_holdout_used"]):
        raise ValueError("V73 development matrix incomplete")
    rows = []
    for system, activations in config["systems"].items():
        for activation in activations:
            capacity = set()
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = run_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    source_checkpoint = (root / config["source_training_root"] /
                                         system / activation / variant / str(seed) / "checkpoint.pt")
                    if (metric["status"] != "LRKZ_V73_EQUAL_ARM_PI_FIDELITY_DEVELOPMENT" or
                            metric["source_hashes"]["config"] != sha(config_path) or
                            metric["source_hashes"]["source_checkpoint"] != sha(source_checkpoint) or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["source_hashes"]["runner"] != sha(root / "rebuttal/run_lrkz_pi_fidelity_pilot_v73.py") or
                            metric["epochs_completed"] != 100 or
                            metric["test_or_holdout_used"]):
                        raise ValueError(f"V73 checkpoint/source mismatch: {folder}")
                    capacity.add(metric["trainable_parameters"])
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "validation_mse": metric["validation_mse"],
                                 "validation_residual": metric["validation_residual"],
                                 "checkpoint_sha256": sha(checkpoint_path)})
            if len(capacity) != 1:
                raise ValueError(f"V73 unequal arm capacity: {system}/{activation}")
    if len(rows) != 9:
        raise ValueError("V73 missing pilot model")
    report = {"status": "PASS_LRKZ_V73_9_EQUAL_BUDGET_DEVELOPMENT_CHECKPOINTS",
              "models": 9, "test_or_holdout_used": False, "rows": rows,
              "source_hashes": {"config": sha(config_path),
                                "launch": sha(launch_path), "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
