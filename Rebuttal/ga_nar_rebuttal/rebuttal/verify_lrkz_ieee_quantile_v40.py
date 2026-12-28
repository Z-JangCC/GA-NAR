"""Verify all 18 train-only distribution-matched random IEEE checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from rebuttal.launch_lrkz_ieee_quantile_v40 import reusable
from rebuttal.run_lrkz_ieee_quantile_v40 import ACTIVATIONS, BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_quantile_random_v40.json"
    output = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TRAIN_V40"
    launch_path = output / "launch_summary.json"
    config, launch = (json.loads(path.read_text()) for path in (config_path, launch_path))
    code_path = root / "rebuttal/run_lrkz_ieee_quantile_v40.py"
    reference_config_path = root / config["source_training_protocol"]
    reference_config = json.loads(reference_config_path.read_text())
    reference_verification_path = root / config["source_reference_training_verification"]
    reference_verification = json.loads(reference_verification_path.read_text())
    if (config["activations"] != ACTIVATIONS or config["seeds"] != [0, 1, 2] or
            config["training"] != BUDGET or reference_config["training"] != BUDGET or
            reference_verification["status"] != "PASS_LRKZ_V36_54_ACTIVE_IEEE_SCALE_POINT_ONE_CHECKPOINTS" or
            launch["expected_jobs"] != 18 or launch["finished_jobs"] != 18 or
            launch["passed_processes"] != 18 or launch["failed_processes"] != 0 or
            launch["config_sha256"] != sha(config_path) or
            launch["training_code_sha256"] != sha(code_path) or
            launch["test_used_for_selection"]):
        raise ValueError("V40 full 18-run matrix or reference budget invalid")
    targets_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TARGETS_V40/targets.npz"
    target_summary_path = targets_path.with_name("summary.json")
    target_verification_path = root / "audits/lrkz_ieee_quantile_targets_v40_verification.json"
    sources = {"reference_training_config": sha(reference_config_path),
               "dataset": sha(root / config["dataset"]),
               "target_bank": sha(targets_path),
               "target_summary": sha(target_summary_path),
               "target_verification": sha(target_verification_path)}
    reference_root = root / config["source_reference_models"]
    rows = []
    for activation in ACTIVATIONS:
        for seed in config["seeds"]:
            folder = output / activation / str(seed)
            if not reusable(folder, root, config_path, code_path):
                raise ValueError(f"V40 checkpoint invalid: {folder}")
            metric = json.loads((folder / "metrics.json").read_text())
            checkpoint = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
            reference = json.loads((reference_root / activation / "projector_random" /
                                    str(seed) / "metrics.json").read_text())
            if ((metric["activation"], metric["seed"], metric["variant"]) !=
                    (activation, seed, "random_quantile_matched") or
                    (checkpoint["activation"], checkpoint["seed"], checkpoint["variant"]) !=
                    (activation, seed, "random_quantile_matched") or
                    metric["trainable_parameters"] != reference["trainable_parameters"] or
                    any(metric["source_hashes"][key] != value for key, value in sources.items()) or
                    metric["geometry_center_count"] != 1024 or
                    metric["best_epoch"] < 0 or metric["best_epoch"] >= BUDGET["epochs"] or
                    metric["test_used_for_training_or_selection"] or
                    metric["test_evaluation_started"] or
                    any(value <= 0 for value in metric["first_gradient_norms"].values())):
                raise ValueError(f"V40 source, capacity or active path invalid: {folder}")
            rows.append({"activation": activation, "seed": seed,
                         "best_epoch": metric["best_epoch"],
                         "trainable_parameters": metric["trainable_parameters"],
                         "checkpoint_sha256": sha(folder / "checkpoint.pt")})
    return {"status": "PASS_LRKZ_V40_18_QUANTILE_RANDOM_ACTIVE_CHECKPOINTS",
            "models": len(rows), "activations": 6, "seeds": 3,
            "capacity_matched_to_v36_random": True,
            "all_controller_gradients_positive": True,
            "test_used_for_training_or_selection": False,
            "original_appendix_j_certified": False,
            "rows": rows,
            "source_hashes": {"config": sha(config_path), "launch": sha(launch_path),
                              "reference_training_verification": sha(reference_verification_path),
                              "target_verification": sha(target_verification_path),
                              "training_code": sha(code_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "models": result["models"]}, indent=2))


if __name__ == "__main__":
    main()
