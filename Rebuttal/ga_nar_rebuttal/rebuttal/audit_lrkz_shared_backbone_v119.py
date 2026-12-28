"""Audit shared-backbone identity and all matched V119 pilot arms."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def audit(root: Path) -> dict:
    cfg_path = root / "configs/lrkz_shared_backbone_pilot_v119.json"
    cfg = json.loads(cfg_path.read_text())
    run_root = root / "rebuttal_runs/LRKZ_SHARED_BACKBONE_PILOT_V119"
    backbone_launch = json.loads((run_root / "backbone_launch_summary.json").read_text())
    adapter_launch = json.loads((run_root / "adapter_launch_summary.json").read_text())
    if (backbone_launch["passed"] != 6 or adapter_launch["passed"] != 18 or
            backbone_launch["source_hashes"]["config"] != sha(cfg_path) or
            adapter_launch["source_hashes"]["config"] != sha(cfg_path)):
        raise ValueError("V119 launch matrix incomplete")
    groups = []
    for system, activations in cfg["systems"].items():
        for activation in activations:
            arm_metrics = {variant: [] for variant in cfg["variants"]}
            for seed in cfg["seeds"]:
                backbone_folder = run_root / "backbones" / system / activation / str(seed)
                backbone_path = backbone_folder / "checkpoint.pt"
                backbone = json.loads((backbone_folder / "metrics.json").read_text())
                if (backbone["source_hashes"]["checkpoint"] != sha(backbone_path) or
                        backbone["epochs_completed"] != cfg["backbone_epochs"]):
                    raise ValueError("V119 backbone source invalid")
                capacities = set()
                for variant in cfg["variants"]:
                    folder = run_root / "adapters" / system / activation / variant / str(seed)
                    metric = json.loads((folder / "metrics.json").read_text())
                    checkpoint_path = folder / "checkpoint.pt"
                    if (metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["source_hashes"]["shared_backbone"] != sha(backbone_path) or
                            metric["epochs_completed"] != cfg["adapter_epochs"] or
                            (variant == "allocation_uniform_exact" and
                             metric["uniform_max_abs_deviation"] > 1e-7)):
                        raise ValueError(f"V119 adapter source invalid: {system}/{activation}/{variant}/{seed}")
                    capacities.add(metric["trainable_parameters"])
                    arm_metrics[variant].append(metric)
                if len(capacities) != 1:
                    raise ValueError("V119 unequal adapter capacity")
            means = {variant: {
                "validation_mse": statistics.mean(row["validation_mse"] for row in entries),
                "validation_residual": statistics.mean(row["validation_residual"] for row in entries),
            } for variant, entries in arm_metrics.items()}
            groups.append({"system": system, "activation": activation,
                           "seed_count": 3, "arm_means": means})
    return {"status": "PASS_LRKZ_V119_SIX_SHARED_BACKBONES_18_MATCHED_ADAPTERS",
            "groups": groups, "backbones": 6, "adapters": 18,
            "source_hashes": {"config": sha(cfg_path),
                              "backbone_launch": sha(run_root / "backbone_launch_summary.json"),
                              "adapter_launch": sha(run_root / "adapter_launch_summary.json"),
                              "auditor": sha(Path(__file__))},
            "scope": "Train/validation-only development pilot; no new physical test labels generated."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "groups": result["groups"]}, indent=2))


if __name__ == "__main__":
    main()
