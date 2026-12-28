"""Verify the matched three-arm V121 development pilot provenance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def audit(root: Path) -> dict:
    cfg_path = root / "configs/lrkz_contrast_allocation_pilot_v121.json"
    cfg = json.loads(cfg_path.read_text())
    run_root = root / "rebuttal_runs/LRKZ_CONTRAST_ALLOCATION_PILOT_V121"
    rows = []
    for variant in cfg["variants"]:
        folder = run_root / "ieee118_acpf" / "swiglu" / variant / "0"
        metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
        metric = json.loads(metric_path.read_text())
        if (metric["status"] != "LRKZ_V121_CONTRAST_ALLOCATION_ADAPTER_TRAINED" or
                metric["source_hashes"]["config"] != sha(cfg_path) or
                metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                metric["source_hashes"]["architecture"] !=
                sha(root / "rebuttal/model_v121.py") or
                metric["source_hashes"]["code"] !=
                sha(root / "rebuttal/train_lrkz_contrast_allocation_v121.py") or
                metric["epochs_completed"] != cfg["adapter_epochs"] or
                (variant == "allocation_uniform_exact" and
                 metric["uniform_max_abs_deviation"] > 1e-7)):
            raise ValueError(f"V121 arm invalid: {variant}")
        rows.append({"variant": variant,
                     "validation_mse": metric["validation_mse"],
                     "validation_residual": metric["validation_residual"],
                     "allocation_train_mean": metric["allocation_train_mean"],
                     "allocation_train_sd": metric["allocation_train_sd"],
                     "trainable_parameters": metric["trainable_parameters"],
                     "shared_backbone_sha256": metric["source_hashes"]["shared_backbone"],
                     "checkpoint_sha256": sha(checkpoint_path)})
    if (len({r["shared_backbone_sha256"] for r in rows}) != 1 or
            len({r["trainable_parameters"] for r in rows}) != 1):
        raise ValueError("V121 backbone or capacity differs by arm")
    return {"status": "PASS_LRKZ_V121_MATCHED_THREE_ARM_TRAIN_ONLY_PILOT",
            "rows": rows, "test_labels_generated": False,
            "source_hashes": {"config": sha(cfg_path),
                              "auditor": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "arms": len(result["rows"])}))


if __name__ == "__main__":
    main()
