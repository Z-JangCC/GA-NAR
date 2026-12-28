"""Verify all 21 rank-matched random/exact-uniform factorial checkpoints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def verify(workspace: Path, root: Path, config_path: Path,
           output: Path) -> dict:
    config = json.loads(config_path.read_text())
    reference_path = root / config["source_training_protocol"]
    reference = json.loads(reference_path.read_text())
    source = json.loads((root / reference["source_training_data_protocol"]).read_text())
    reference_audit_path = root / config["source_v99_training_verification"]
    reference_audit = json.loads(reference_audit_path.read_text())
    reference_rows = {(row["system"], row["activation"], row["variant"], row["seed"]): row
                      for row in reference_audit["rows"]}
    model_root = root / "rebuttal_runs/LRKZ_FACTORIAL_RU_TRAIN_V106"
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    runner = root / "rebuttal/train_lrkz_ru_v106.py"
    if (config["protocol_id"] != "LRKZ_H7_RANDOM_PROJECTOR_EXACT_UNIFORM_FACTORIAL_V106" or
            launch["status"] != "LRKZ_V106_21_RANDOM_EXACT_UNIFORM_TRAININGS_COMPLETE" or
            launch["passed_jobs"] != 21 or launch["failed_jobs"] or
            launch["source_hashes"]["config"] != sha(config_path) or
            launch["source_hashes"]["runner"] != sha(runner) or
            reference_audit["status"] !=
                "PASS_LRKZ_V99_63_EXACT_TRACE_MATCHED_CHECKPOINTS" or
            reference_audit["models"] != 63):
        raise ValueError("V106 full training/reference matrix invalid")
    rows = []
    torch.set_num_threads(4)
    for system, activations in config["systems"].items():
        dataset_path, old_path, old_audit_path = source_paths(
            workspace, root, source, system)
        target_path = root / reference["target_root"] / system / "targets.npz"
        target_summary_path = target_path.with_name("summary.json")
        with np.load(target_path, allow_pickle=False) as bank:
            projectors = bank["projectors"]
        with np.load(dataset_path, allow_pickle=False) as data:
            q = data["q"]
            x_val = ((q[data["val"].astype(int)] - data["q_mean"]) /
                     data["q_scale"]).astype(np.float32)
            output_dim = data["z"].shape[1]
        for activation in activations:
            for seed in config["seeds"]:
                folder = (model_root / system / activation /
                          "random_uniform_exact" / str(seed))
                metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                metric = json.loads(metric_path.read_text())
                hashes = metric["source_hashes"]
                reference_row = reference_rows[(system, activation,
                                                "allocation_uniform_exact", seed)]
                if (metric["status"] !=
                        "LRKZ_V106_RANDOM_PROJECTOR_EXACT_UNIFORM_CHECKPOINT" or
                        metric["descriptor_stage_epochs_completed"] != 300 or
                        metric["prediction_stage_epochs_completed"] != 400 or
                        metric["test_or_holdout_used_for_training_or_selection"] or
                        hashes["config"] != sha(config_path) or
                        hashes["reference_training_config"] != sha(reference_path) or
                        hashes["reference_training_audit"] != sha(reference_audit_path) or
                        hashes["dataset"] != sha(dataset_path) or
                        hashes["old_targets"] != sha(old_path) or
                        hashes["old_target_verification"] != sha(old_audit_path) or
                        hashes["exact_targets"] != sha(target_path) or
                        hashes["exact_target_summary"] != sha(target_summary_path) or
                        hashes["training_code"] != sha(runner) or
                        hashes["checkpoint"] != sha(checkpoint_path) or
                        metric["total_parameters"] != reference_row["total_parameters"] or
                        metric["stage_b_trainable_parameters"] !=
                        reference_row["stage_b_trainable_parameters"]):
                    raise ValueError(f"V106 source, budget or capacity mismatch: {folder}")
                payload = torch.load(checkpoint_path, map_location="cpu",
                                     weights_only=True)
                state = payload["state_dict"]
                if (payload["protocol_id"] != config["protocol_id"] or
                        not np.allclose(state["projector"].numpy(),
                                        projectors[seed + 1], atol=1e-6, rtol=0) or
                        torch.count_nonzero(state["pi_head.weight"]) or
                        abs(float(state["pi_head.bias"][0] -
                                  state["pi_head.bias"][1])) > 1e-9):
                    raise ValueError(f"V106 random projector or exact U invalid: {folder}")
                model = CalibratedGANR(q.shape[1], output_dim,
                                       projectors[seed + 1], activation,
                                       adapter_scale=config["stage_b"]["adapter_scale"],
                                       allocation_temperature=1.0)
                model.load_state_dict(state, strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    deviations = []
                    for start in range(0, len(x_val), 256):
                        _, aux = model(torch.from_numpy(
                            x_val[start:start + 256]).double(), return_aux=True)
                        deviations.append(float((aux["pi"] - .5).abs().max()))
                maximum = max(deviations)
                if maximum > config["uniform_realized_allocation_tolerance"]:
                    raise ValueError(f"V106 inference allocation varies: {folder}")
                rows.append({"system": system, "activation": activation,
                             "variant": "random_uniform_exact", "seed": seed,
                             "checkpoint_sha256": sha(checkpoint_path),
                             "metrics_sha256": sha(metric_path),
                             "total_parameters": metric["total_parameters"],
                             "stage_b_trainable_parameters":
                                 metric["stage_b_trainable_parameters"],
                             "uniform_inference_max_abs_deviation": maximum,
                             "validation_mse": metric["validation_mse"]})
    if len(rows) != 21:
        raise ValueError("V106 factorial matrix incomplete")
    result = {"status": "PASS_LRKZ_V106_21_MATCHED_RANDOM_EXACT_UNIFORM_CHECKPOINTS",
              "models": 21, "settings": 7, "rows": rows,
              "max_uniform_inference_deviation": max(
                  row["uniform_inference_max_abs_deviation"] for row in rows),
              "source_hashes": {"config": sha(config_path),
                                "reference_audit": sha(reference_audit_path),
                                "launcher": sha(launch_path),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve(),
                    args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"],
                      "models": result["models"],
                      "max_uniform_inference_deviation":
                          result["max_uniform_inference_deviation"]}, indent=2))


if __name__ == "__main__":
    main()
