"""Verify all V68/V69 train/validation development checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def verify(root: Path, output: Path) -> dict:
    phases = [
        ("V68", root / "configs/lrkz_branch_balance_pilot_v68.json",
         root / "rebuttal_runs/LRKZ_BRANCH_BALANCE_PILOT_V68", 18),
        ("V69", root / "configs/lrkz_calibrated_pilot_v69.json",
         root / "rebuttal_runs/LRKZ_CALIBRATED_PILOT_V69", 9),
    ]
    rows = []
    for phase, config_path, run_root, expected in phases:
        config = json.loads(config_path.read_text())
        launch_path = run_root / "launch_summary.json"
        launch = json.loads(launch_path.read_text())
        if (launch["expected_jobs"] != expected or launch["passed_jobs"] != expected or
                launch["failed_jobs"] or not config["development_only"] or
                config["test_or_holdout_used"]):
            raise ValueError(f"{phase} development matrix incomplete")
        candidates = config.get("candidates", {"single": None})
        for system, activations in config["systems"].items():
            for activation in activations:
                capacities = set()
                for variant in config["variants"]:
                    for candidate in candidates:
                        for seed in config["seeds"]:
                            folder = run_root / system / activation / variant
                            if phase == "V68":
                                folder /= candidate
                            folder /= str(seed)
                            metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                            metric = json.loads(metric_path.read_text())
                            if (metric["source_hashes"]["config"] != sha(config_path) or
                                    metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                                    metric["epochs_completed"] != config["epochs"] or
                                    metric["test_or_holdout_used"] or
                                    (metric["system"], metric["activation"], metric["variant"],
                                     metric["seed"]) != (system, activation, variant, seed)):
                                raise ValueError(f"{phase} checkpoint mismatch: {folder}")
                            capacities.add(metric["trainable_parameters"])
                            rows.append({"phase": phase, "system": system,
                                         "activation": activation, "variant": variant,
                                         "candidate": candidate, "seed": seed,
                                         "validation_mse": metric["validation_mse"],
                                         "validation_residual": metric["validation_residual"],
                                         "checkpoint_sha256": sha(checkpoint_path)})
                if len(capacities) != 1:
                    raise ValueError(f"{phase} unequal capacity: {system}/{activation}")
    if len(rows) != 27:
        raise ValueError("V68/V69 missing development jobs")
    report = {"status": "PASS_LRKZ_V68_V69_27_MATCHED_DEVELOPMENT_CHECKPOINTS",
              "models": len(rows), "development_only": True,
              "test_or_holdout_used": False, "rows": rows,
              "source_hashes": {"v68_config": sha(phases[0][1]),
                                "v69_config": sha(phases[1][1]),
                                "v68_launch": sha(phases[0][2] / "launch_summary.json"),
                                "v69_launch": sha(phases[1][2] / "launch_summary.json"),
                                "code": sha(Path(__file__))}}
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
