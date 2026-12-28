"""Diagnose descriptor uptake, modulation and validation/holdout alignment."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_equal_search_v65 import source_paths
from rebuttal.run_lrkz_nonphysical_v63 import pseudo_targets


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((prediction - target) ** 2)))


def audit(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_equal_search_v65.json"
    config = json.loads(config_path.read_text())
    training_audit_path = root / "audits/lrkz_equal_search_v65_training_verification.json"
    training_audit = json.loads(training_audit_path.read_text())
    holdout_audit_path = root / "audits/lrkz_equal_search_v66_holdout_verification.json"
    holdout_audit = json.loads(holdout_audit_path.read_text())
    evaluation_path = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_EVAL_V66/summary.json"
    evaluation = json.loads(evaluation_path.read_text())
    selection_path = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_TRAIN_V65/selection_summary.json"
    selection = json.loads(selection_path.read_text())
    if (training_audit["status"] != "PASS_LRKZ_V65_140_EQUAL_BUDGET_SEARCH_CHECKPOINTS" or
            training_audit["selected_models"] != 105 or
            holdout_audit["status"] != "PASS_LRKZ_V66_105_SELECTED_CHECKPOINT_VECTOR_REPLAY" or
            holdout_audit["source_hashes"]["evaluation"] != sha(evaluation_path) or
            evaluation["models"] != 105 or
            selection["status"] != "LRKZ_V65_VALIDATION_ONLY_CANDIDATES_SELECTED"):
        raise ValueError("V65/V66 frozen evidence incomplete")
    model_root = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_TRAIN_V65"
    evaluation_rows = {(row["system"], row["activation"], row["variant"], row["seed"]): row
                       for row in evaluation["rows"]}
    torch.set_num_threads(4)
    rows = []
    for system, activations in config["systems"].items():
        dataset_path, target_path, _ = source_paths(workspace, root, config, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
            q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                               ("q_mean", "q_scale", "z_mean", "z_scale"))
            val = data["val"].astype(int)
            retained = (data["retained_output_indices"].astype(int)
                        if system == "ieee118_acpf" else None)
            removed = (data["removed_output_indices"].astype(int)
                       if system == "ieee118_acpf" else None)
            fixed = data["fixed_output_values"] if system == "ieee118_acpf" else None
            output_dim = int(data["original_output_dimension"]) if system == "ieee118_acpf" else z.shape[1]
        with np.load(target_path, allow_pickle=False) as bank:
            indices, centers, rho_target, pi_targets, projectors = (
                bank[key] for key in ("center_indices", "centers", "rho", "pi", "projectors"))
        if not np.array_equal(centers, q[indices]):
            raise ValueError("V65 train centers changed")
        x = ((q - q_mean) / q_scale).astype(np.float32)
        y_val = ((z[val] - z_mean) / z_scale).astype(np.float32)
        physics = make_system(system)
        for activation in activations:
            for variant in config["variants"]:
                candidate = selection["selected_candidates"][f"{system}/{activation}/{variant}"]
                budget = config["candidate_grid"][candidate]
                for seed in config["seeds"]:
                    key = system, activation, variant, seed
                    heldout = evaluation_rows[key]
                    folder = model_root / system / activation / variant / candidate / str(seed)
                    checkpoint_path = folder / "checkpoint.pt"
                    metrics = json.loads((folder / "metrics.json").read_text())
                    if (metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            heldout["checkpoint_sha256"] != sha(checkpoint_path)):
                        raise ValueError(f"V65 checkpoint changed: {key}")
                    projector_index = (seed + 1 if variant in
                                       ("projector_random", "random_input_conditioning",
                                        "random_uniform_no_physics") else 0)
                    model = PaperFaithfulGANR(q.shape[1], z.shape[1],
                                              projectors[projector_index], activation,
                                              adapter_scale=budget["adapter_scale"])
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    if variant == "random_input_conditioning":
                        rho, pi = pseudo_targets(x[indices].astype(np.float64), seed)
                    elif variant == "random_uniform_no_physics":
                        rho = np.full(len(indices), .5)
                        pi = np.full((len(indices), 2), .5)
                    else:
                        rho = rho_target
                        pi = (np.full((len(indices), 2), .5)
                              if variant == "allocation_uniform" else
                              pi_targets[projector_index])
                    rho_hat, pi_hat = [], []
                    mod_sq = np.zeros(4, dtype=np.float64)
                    gate_sq = np.zeros(4, dtype=np.float64)
                    with torch.no_grad():
                        for start in range(0, len(indices), 128):
                            xb = torch.from_numpy(x[indices[start:start + 128]]).double()
                            _, aux = model(xb, return_aux=True, return_diagnostics=True)
                            rho_hat.append(aux["rho"].numpy())
                            pi_hat.append(aux["pi"].numpy())
                            for layer, diagnostic in enumerate(model.last_diagnostics):
                                mod_sq[layer] += float(diagnostic["modulation"].square().sum())
                                gate_sq[layer] += float(diagnostic["base_gate"].square().sum())
                    rho_prediction = np.concatenate(rho_hat)
                    pi_prediction = np.concatenate(pi_hat)
                    rho_const = rmse(np.full_like(rho, rho.mean()), rho)
                    pi_const = rmse(np.broadcast_to(pi.mean(axis=0), pi.shape), pi)
                    with torch.no_grad():
                        pred_val = np.concatenate([
                            model(torch.from_numpy(x[val[start:start + 256]]).double()).numpy()
                            for start in range(0, len(val), 256)])
                    val_mse = float(np.mean((pred_val - y_val) ** 2))
                    physical_val = pred_val * z_scale + z_mean
                    if system == "ieee118_acpf":
                        full = np.empty((len(val), output_dim))
                        full[:, retained] = physical_val
                        full[:, removed] = fixed
                        physical_val = full
                    val_residual = float(np.mean([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension)
                        for state, parameter in zip(physical_val, q[val])]))
                    if abs(val_mse - metrics["best_val_prediction_mse"]) > 5e-8:
                        raise ValueError(f"V65 validation checkpoint does not replay: {key}")
                    rows.append({
                        "system": system, "activation": activation,
                        "variant": variant, "seed": seed, "candidate": candidate,
                        "best_epoch": metrics["best_epoch"],
                        "validation_mse": val_mse,
                        "validation_residual": val_residual,
                        "holdout_mse": heldout["mse_std"],
                        "holdout_residual": heldout["residual_mean"],
                        "rho_fit_over_constant": rmse(rho_prediction, rho) / rho_const if rho_const > 1e-12 else None,
                        "pi_fit_over_constant": rmse(pi_prediction, pi) / pi_const if pi_const > 1e-12 else None,
                        "rho_target_sd": float(np.std(rho, ddof=1)),
                        "rho_prediction_sd": float(np.std(rho_prediction, ddof=1)),
                        "pi_target_dominant_sd": float(np.std(pi[:, 0], ddof=1)),
                        "pi_prediction_dominant_sd": float(np.std(pi_prediction[:, 0], ddof=1)),
                        "modulation_to_base_rms": float(np.sqrt(mod_sq.sum() / gate_sq.sum())),
                        "checkpoint_sha256": sha(checkpoint_path),
                    })
    if len(rows) != 105:
        raise ValueError("V65/V66 root-cause matrix incomplete")
    summaries = []
    for system, activations in config["systems"].items():
        for activation in activations:
            for variant in config["variants"]:
                part = [row for row in rows if (row["system"], row["activation"], row["variant"]) ==
                        (system, activation, variant)]
                summaries.append({
                    "system": system, "activation": activation, "variant": variant,
                    "validation_mse_mean": statistics.mean(row["validation_mse"] for row in part),
                    "validation_residual_mean": statistics.mean(row["validation_residual"] for row in part),
                    "holdout_mse_mean": statistics.mean(row["holdout_mse"] for row in part),
                    "holdout_residual_mean": statistics.mean(row["holdout_residual"] for row in part),
                    "mean_best_epoch": statistics.mean(row["best_epoch"] for row in part),
                    "rho_fit_over_constant_mean": statistics.mean(
                        row["rho_fit_over_constant"] for row in part if row["rho_fit_over_constant"] is not None)
                        if any(row["rho_fit_over_constant"] is not None for row in part) else None,
                    "pi_fit_over_constant_mean": statistics.mean(
                        row["pi_fit_over_constant"] for row in part if row["pi_fit_over_constant"] is not None)
                        if any(row["pi_fit_over_constant"] is not None for row in part) else None,
                    "modulation_to_base_rms_mean": statistics.mean(
                        row["modulation_to_base_rms"] for row in part),
                })
    return {
        "status": "LRKZ_V67_POSTHOC_V65_V66_ROOT_CAUSE_AUDIT",
        "models": 105, "settings": 7,
        "rows": rows, "summaries": summaries,
        "validation_physics_used_only_for_diagnostic": True,
        "holdout_used_for_model_selection": False,
        "posthoc_not_preregistered": True,
        "source_hashes": {"config": sha(config_path),
                          "training_audit": sha(training_audit_path),
                          "holdout_audit": sha(holdout_audit_path),
                          "evaluation": sha(evaluation_path),
                          "selection": sha(selection_path),
                          "code": sha(Path(__file__))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "models": result["models"]},
                     indent=2))


if __name__ == "__main__":
    main()
