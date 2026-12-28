"""Verify 63 matched exact-trace P/R/U checkpoints before new labels exist."""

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
    source_path = root / config["source_training_data_protocol"]
    source = json.loads(source_path.read_text())
    target_root = root / config["target_root"]
    gate_path = root / config["target_verification"]
    gate = json.loads(gate_path.read_text())
    model_root = root / "rebuttal_runs/LRKZ_EXACT_TRACE_TRAIN_V99"
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    runner = root / "rebuttal/train_lrkz_exact_trace_v99.py"
    if (config["protocol_id"] != "LRKZ_H7_EXACT_TRACE_NORMALIZED_DESCRIPTORS_V99" or
            gate["status"] != "PASS_LRKZ_V97_EXACT_TRAIN_TRACE_TARGET_REPLAY" or
            not gate["target_reliability_gate_pass"] or
            launch["status"] != "LRKZ_V99_63_EXACT_TRACE_TRAININGS_COMPLETE" or
            launch["passed_jobs"] != 63 or launch["failed_jobs"] or
            launch["source_hashes"]["config"] != sha(config_path) or
            launch["source_hashes"]["target_gate"] != sha(gate_path) or
            launch["source_hashes"]["runner"] != sha(runner)):
        raise ValueError("V99 complete training or exact target gate invalid")
    rows = []
    torch.set_num_threads(4)
    for system, activations in config["systems"].items():
        dataset_path, old_target_path, old_audit_path = source_paths(
            workspace, root, source, system)
        target_path = target_root / system / "targets.npz"
        target_summary_path = target_root / system / "summary.json"
        target_summary = json.loads(target_summary_path.read_text())
        with np.load(target_path, allow_pickle=False) as bank:
            projectors = bank["projectors"]
        with np.load(dataset_path, allow_pickle=False) as data:
            q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
            val_ids = data["val"].astype(int)
            output_dim = data["z"].shape[1]
        if (target_summary["source_hashes"]["targets"] != sha(target_path) or
                not target_summary["target_reliability_gate_pass"] or
                projectors.shape[0] != 4):
            raise ValueError(f"V99 target bank invalid: {system}")
        x_val = ((q[val_ids] - q_mean) / q_scale).astype(np.float32)
        for activation in activations:
            capacities, totals = set(), set()
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path = folder / "metrics.json"
                    checkpoint_path = folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    hashes = metric["source_hashes"]
                    if (metric["status"] != "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT" or
                            (metric["system"], metric["activation"],
                             metric["variant"], metric["seed"]) !=
                            (system, activation, variant, seed) or
                            metric["descriptor_stage_epochs_completed"] !=
                            config["stage_a"]["epochs"] or
                            metric["prediction_stage_epochs_completed"] !=
                            config["stage_b"]["epochs"] or
                            metric["test_or_holdout_used_for_training_or_selection"] or
                            hashes["config"] != sha(config_path) or
                            hashes["source_protocol"] != sha(source_path) or
                            hashes["dataset"] != sha(dataset_path) or
                            hashes["old_targets"] != sha(old_target_path) or
                            hashes["old_target_verification"] != sha(old_audit_path) or
                            hashes["exact_targets"] != sha(target_path) or
                            hashes["exact_target_summary"] != sha(target_summary_path) or
                            hashes["exact_target_verification"] != sha(gate_path) or
                            hashes["training_code"] != sha(runner) or
                            hashes["checkpoint"] != sha(checkpoint_path)):
                        raise ValueError(f"V99 checkpoint provenance invalid: {folder}")
                    payload = torch.load(checkpoint_path, map_location="cpu",
                                         weights_only=True)
                    index = seed + 1 if variant == "projector_random" else 0
                    state = payload["state_dict"]
                    if (payload["protocol_id"] != config["protocol_id"] or
                            not np.allclose(state["projector"].numpy(),
                                            projectors[index], atol=1e-6, rtol=0) or
                            abs(float(np.trace(projectors[index])) -
                                config["rank_by_system"][system]) > 1e-8):
                        raise ValueError(f"V99 projector mismatch: {folder}")
                    uniform_deviation = None
                    if variant == "allocation_uniform_exact":
                        if (torch.count_nonzero(state["pi_head.weight"]) or
                                torch.abs(state["pi_head.bias"][0] -
                                          state["pi_head.bias"][1]) > 1e-10):
                            raise ValueError(f"V99 exact U pi head changed: {folder}")
                        model = CalibratedGANR(q.shape[1], output_dim,
                                               projectors[index], activation,
                                               adapter_scale=config["stage_b"]["adapter_scale"],
                                               allocation_temperature=1.0)
                        model.load_state_dict(state, strict=True)
                        model = model.double().eval()
                        with torch.no_grad():
                            deviations = []
                            for start in range(0, len(x_val), 256):
                                _, aux = model(
                                    torch.from_numpy(x_val[start:start + 256]).double(),
                                    return_aux=True)
                                deviations.append(float((aux["pi"] - .5).abs().max()))
                        uniform_deviation = max(deviations)
                        if uniform_deviation > config["uniform_realized_allocation_tolerance"]:
                            raise ValueError(f"V99 U inference allocation varies: {folder}")
                    capacities.add(metric["stage_b_trainable_parameters"])
                    totals.add(metric["total_parameters"])
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "stage_b_trainable_parameters":
                                     metric["stage_b_trainable_parameters"],
                                 "total_parameters": metric["total_parameters"],
                                 "descriptor_val_pi_fit_ratio":
                                     metric["descriptor_val_pi_fit_ratio"],
                                 "validation_mse": metric["validation_mse"],
                                 "uniform_inference_max_abs_deviation": uniform_deviation,
                                 "checkpoint_sha256": hashes["checkpoint"],
                                 "metrics_sha256": sha(metric_path)})
            if len(capacities) != 1 or len(totals) != 1:
                raise ValueError(f"V99 unequal model capacity: {system}/{activation}")
    if len(rows) != 63:
        raise ValueError("V99 63-model matrix incomplete")
    result = {"status": "PASS_LRKZ_V99_63_EXACT_TRACE_MATCHED_CHECKPOINTS",
              "models": 63, "settings": 7,
              "uniform_models": sum(row["variant"] == "allocation_uniform_exact"
                                    for row in rows),
              "max_uniform_inference_deviation": max(
                  row["uniform_inference_max_abs_deviation"] or 0 for row in rows),
              "same_total_and_stage_b_trainable_capacity": True,
              "test_or_holdout_used_for_training_or_selection": False,
              "rows": rows,
              "source_hashes": {"config": sha(config_path),
                                "target_gate": sha(gate_path),
                                "launch": sha(launch_path),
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
