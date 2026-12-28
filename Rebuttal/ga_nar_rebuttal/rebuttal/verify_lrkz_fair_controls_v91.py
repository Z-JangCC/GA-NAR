"""Audit all two-stage P/R/U checkpoints and realized uniform allocation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.model_v69 import CalibratedGANR
from rebuttal.build_lrkz_heat_revised_targets_v51 import pi_from_raw
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def verify(workspace: Path, root: Path, config_path: Path,
           output: Path) -> dict:
    config = json.loads(config_path.read_text())
    source_path = root / config["source_training_data_protocol"]
    source = json.loads(source_path.read_text())
    model_root = root / "rebuttal_runs/LRKZ_FAIR_CONTROLS_TRAIN_V91"
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_TWO_STAGE_FAIR_PROJECTOR_ALLOCATION_CONTROLS_V91" or
            launch["status"] != "LRKZ_V91_63_TWO_STAGE_TRAININGS_COMPLETE" or
            launch["passed_jobs"] != 63 or launch["failed_jobs"] or
            launch["source_hashes"]["config"] != sha(config_path) or
            launch["source_hashes"]["runner"] != sha(root / "rebuttal/train_lrkz_fair_controls_v91.py")):
        raise ValueError("V91 complete training matrix invalid")
    rows = []
    target_configs = {
        "ieee118_acpf": "configs/lrkz_ieee_revised_gate_v34.json",
        "kuramoto64": "configs/lrkz_kuramoto_revised_controls_v53.json",
        "nonlinear_heat_fem": "configs/lrkz_heat_revised_gate_targets_v51.json",
    }
    torch.set_num_threads(4)
    for system, activations in config["systems"].items():
        dataset_path, target_path, target_audit_path = source_paths(workspace, root, source, system)
        target_audit = json.loads(target_audit_path.read_text())
        with np.load(target_path, allow_pickle=False) as bank:
            projectors, pi, rho = (bank[key] for key in
                                   ("projectors", "pi", "rho"))
            random_raw = (bank["random_raw_scores"] if system == "ieee118_acpf"
                          else bank["raw_scores"][1:])
        with np.load(dataset_path, allow_pickle=False) as data:
            q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
            val_ids = data["val"].astype(int)
            output_dim = data["z"].shape[1]
        if (target_audit["source_hashes"]["targets"] != sha(target_path) or
                target_audit["rank"] != config["rank_by_system"][system] or
                projectors.shape[0] != 4 or pi.shape[0] != 4 or
                not np.allclose(pi.sum(-1), 1, atol=1e-10, rtol=0)):
            raise ValueError(f"V91 target bank invalid: {system}")
        target_config_path = root / target_configs[system]
        target_config = json.loads(target_config_path.read_text())
        if (target_audit["source_hashes"]["config"] != sha(target_config_path) or
                len(target_config["random_projector_seeds"]) != 3 or
                len(random_raw) != 3):
            raise ValueError(f"V91 random target provenance invalid: {system}")
        for index, seed_value in enumerate(target_config["random_projector_seeds"]):
            dimension = projectors.shape[-1]
            rank = config["rank_by_system"][system]
            basis, _ = np.linalg.qr(np.random.default_rng(seed_value).normal(
                size=(dimension, dimension)))
            replay_projector = basis[:, :rank] @ basis[:, :rank].T
            replay_pi = pi_from_raw(random_raw[index], rank, dimension)
            if (not np.allclose(projectors[index + 1], replay_projector,
                                atol=1e-10, rtol=0) or
                    not np.allclose(pi[index + 1], replay_pi,
                                    atol=1e-10, rtol=0)):
                raise ValueError(f"V91 random projector or recomputed target differs: {system}/{index}")
        x_val = ((q[val_ids] - q_mean) / q_scale).astype(np.float32)
        for activation in activations:
            capacities, totals = set(), set()
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    hashes = metric["source_hashes"]
                    if (metric["status"] != "LRKZ_V91_TWO_STAGE_FAIR_CONTROL_CHECKPOINT" or
                            (metric["system"], metric["activation"], metric["variant"],
                             metric["seed"]) != (system, activation, variant, seed) or
                            metric["descriptor_stage_epochs_completed"] != config["stage_a"]["epochs"] or
                            metric["prediction_stage_epochs_completed"] != config["stage_b"]["epochs"] or
                            metric["test_or_holdout_used_for_training_or_selection"] or
                            hashes["config"] != sha(config_path) or
                            hashes["source_protocol"] != sha(source_path) or
                            hashes["dataset"] != sha(dataset_path) or
                            hashes["targets"] != sha(target_path) or
                            hashes["target_verification"] != sha(target_audit_path) or
                            hashes["model_v68"] != sha(root / "rebuttal/model_v68.py") or
                            hashes["model_v69"] != sha(root / "rebuttal/model_v69.py") or
                            hashes["training_code"] != sha(root / "rebuttal/train_lrkz_fair_controls_v91.py") or
                            hashes["checkpoint"] != sha(checkpoint_path)):
                        raise ValueError(f"V91 checkpoint source mismatch: {folder}")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    state = payload["state_dict"]
                    if (payload["protocol_id"] != config["protocol_id"] or
                            not np.allclose(state["projector"].numpy(),
                                            projectors[projector_index], atol=1e-6, rtol=0) or
                            abs(float(np.trace(projectors[projector_index])) -
                                config["rank_by_system"][system]) > 1e-8):
                        raise ValueError(f"V91 rank/projector mismatch: {folder}")
                    uniform_dev = None
                    if variant == "allocation_uniform_exact":
                        if (torch.count_nonzero(state["pi_head.weight"]) or
                                torch.count_nonzero(state["pi_head.bias"])):
                            raise ValueError(f"V91 U pi head is not zero: {folder}")
                        model = CalibratedGANR(q.shape[1], output_dim,
                                               projectors[projector_index], activation,
                                               adapter_scale=config["stage_b"]["adapter_scale"],
                                               allocation_temperature=1.0)
                        model.load_state_dict(state, strict=True)
                        model = model.double().eval()
                        with torch.no_grad():
                            deviations = []
                            for start in range(0, len(x_val), 256):
                                _, aux = model(torch.from_numpy(x_val[start:start + 256]).double(),
                                               return_aux=True)
                                deviations.append(float((aux["pi"] - .5).abs().max()))
                        uniform_dev = max(deviations)
                        if uniform_dev > config["uniform_realized_allocation_tolerance"]:
                            raise ValueError(f"V91 U inference allocation varies: {folder}")
                    capacities.add(metric["stage_b_trainable_parameters"])
                    totals.add(metric["total_parameters"])
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "stage_b_trainable_parameters": metric["stage_b_trainable_parameters"],
                                 "total_parameters": metric["total_parameters"],
                                 "descriptor_val_pi_rmse": metric["descriptor_val_pi_rmse"],
                                 "uniform_inference_max_abs_deviation": uniform_dev,
                                 "validation_mse": metric["validation_mse"],
                                 "validation_residual": metric["validation_residual"],
                                 "checkpoint_sha256": hashes["checkpoint"],
                                 "metrics_sha256": sha(metric_path)})
            if len(capacities) != 1 or len(totals) != 1:
                raise ValueError(f"V91 unequal capacity within setting: {system}/{activation}")
    if len(rows) != 63:
        raise ValueError("V91 63-model matrix incomplete")
    result = {"status": "PASS_LRKZ_V91_63_TWO_STAGE_MATCHED_FAIR_CONTROLS",
              "models": 63, "settings": 7,
              "uniform_models": sum(row["variant"] == "allocation_uniform_exact" for row in rows),
              "max_uniform_inference_deviation": max(
                  row["uniform_inference_max_abs_deviation"] or 0 for row in rows),
              "same_total_and_stage_b_trainable_capacity": True,
              "all_random_projectors_rank_matched": True,
              "test_or_holdout_used_for_training_or_selection": False,
              "rows": rows,
              "source_hashes": {"config": sha(config_path),
                                "launch": sha(launch_path),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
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
