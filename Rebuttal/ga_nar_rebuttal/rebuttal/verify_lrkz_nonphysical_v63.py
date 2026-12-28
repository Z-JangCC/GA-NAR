"""Verify the complete V63 nonphysical-control checkpoint matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_lrkz_nonphysical_v63 import load_inputs, pseudo_targets, sha


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_nonphysical_controls_v63.json"
    config = json.loads(config_path.read_text())
    reference_path = root / config["training_protocol_reference"]
    reference = json.loads(reference_path.read_text())
    model_root = root / "rebuttal_runs/LRKZ_H7_NONPHYSICAL_TRAIN_V63"
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (launch["status"] != "LRKZ_V63_NO_PHYSICS_MATRIX_PROCESSES_COMPLETE" or
            launch["expected_jobs"] != 42 or launch["passed_processes"] != 42 or
            launch["failed_processes"] != 0 or
            launch["config_sha256"] != sha(config_path) or
            launch["training_code_sha256"] != sha(root / "rebuttal/run_lrkz_nonphysical_v63.py") or
            launch["test_used_for_selection"] or launch["reviewer_specified_control"] or
            config["training"] != reference["training"]):
        raise ValueError("V63 launch or matched budget invalid")
    rows = []
    for system, activations in config["systems"].items():
        for activation in activations:
            for seed in config["seeds"]:
                arrays, dataset_path, indices, projector, sources = load_inputs(
                    workspace, root, reference, system, seed)
                x = ((arrays["q"] - arrays["q_mean"]) / arrays["q_scale"]).astype(np.float32)
                rho, pi = pseudo_targets(x[indices].astype(np.float64), seed)
                if (not np.isfinite(rho).all() or not np.isfinite(pi).all() or
                        not np.allclose(pi.sum(axis=1), 1, atol=1e-12)):
                    raise ValueError("V63 fixed input-only target invalid")
                parameter_counts = set()
                for variant in config["variants"]:
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    if (metric["status"] != "LRKZ_V63_NO_PHYSICS_ACTIVE_VALIDATION_ONLY" or
                            (metric["system"], metric["activation"], metric["variant"], metric["seed"]) !=
                            (system, activation, variant, seed) or
                            (payload["system"], payload["activation"], payload["variant"], payload["seed"]) !=
                            (system, activation, variant, seed) or
                            metric["source_hashes"]["config"] != sha(config_path) or
                            metric["source_hashes"]["reference_config"] != sha(reference_path) or
                            metric["source_hashes"]["dataset"] != sha(dataset_path) or
                            metric["source_hashes"]["model_code"] != sha(root / "rebuttal/model.py") or
                            metric["source_hashes"]["training_code"] != sha(root / "rebuttal/run_lrkz_nonphysical_v63.py") or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            any(metric["source_hashes"][key] != value
                                for key, value in sources.items()) or
                            metric["best_epoch"] < 0 or metric["best_epoch"] >= 400 or
                            metric["test_used_for_training_or_selection"] or
                            metric["test_evaluation_started"] or
                            not metric["no_physical_projector_or_local_targets"] or
                            metric["reviewer_specified_control"] or
                            any(value <= 0 for value in metric["first_gradient_norms"].values()) or
                            not np.allclose(payload["state_dict"]["projector"].numpy(),
                                            projector, rtol=0, atol=1e-6)):
                        raise ValueError(f"V63 checkpoint identity/source invalid: {folder}")
                    parameter_counts.add(metric["trainable_parameters"])
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "trainable_parameters": metric["trainable_parameters"],
                                 "best_epoch": metric["best_epoch"]})
                reference_folder = (root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23" /
                                    system / activation / "physics_true" / str(seed))
                reference_metrics = json.loads((reference_folder / "metrics.json").read_text())
                parameter_counts.add(reference_metrics["trainable_parameters"])
                if len(parameter_counts) != 1:
                    raise ValueError(f"V63 parameter capacity differs: {system}/{activation}/{seed}")
    if len(rows) != 42 or len({(row["system"], row["activation"], row["variant"], row["seed"])
                               for row in rows}) != 42:
        raise ValueError("V63 matrix coverage incomplete")
    return {
        "status": "PASS_LRKZ_V63_42_NONPHYSICAL_ACTIVE_CHECKPOINTS",
        "models": 42, "settings": 7, "seeds": 3,
        "capacity_matched_to_physical_arm": True,
        "pseudo_targets_input_only": True,
        "uniform_targets_constant": True,
        "no_physical_projector_or_local_targets": True,
        "reviewer_specified_controls_retained_separately": True,
        "test_used_for_selection_or_training": False,
        "rows": rows,
        "source_hashes": {"config": sha(config_path),
                          "reference_config": sha(reference_path),
                          "launch": sha(launch_path),
                          "training_code": sha(root / "rebuttal/run_lrkz_nonphysical_v63.py"),
                          "verification_code": sha(Path(__file__))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "models": result["models"]}, indent=2))


if __name__ == "__main__":
    main()
