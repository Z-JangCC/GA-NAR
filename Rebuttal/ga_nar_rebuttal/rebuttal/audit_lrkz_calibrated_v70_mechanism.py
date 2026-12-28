"""Train-center-only descriptor uptake audit for the 63 V70 models."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def audit(workspace: Path, root: Path, output: Path) -> dict:
    config_path = root / "configs/lrkz_calibrated_full_v70.json"
    config = json.loads(config_path.read_text())
    source = json.loads((root / config["source_protocol"]).read_text())
    verification_path = root / "audits/lrkz_calibrated_full_v70_training_verification.json"
    verified = json.loads(verification_path.read_text())
    if verified["status"] != "PASS_LRKZ_V70_63_MATCHED_FROZEN_CHECKPOINTS":
        raise ValueError("V70 full model audit required")
    model_root = root / "rebuttal_runs/LRKZ_CALIBRATED_FULL_TRAIN_V70"
    torch.set_num_threads(4)
    rows = []
    for system, activations in config["systems"].items():
        dataset_path, target_path, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
            output_dim = data["z"].shape[1]
        with np.load(target_path, allow_pickle=False) as bank:
            indices, centers, rho_target, pi_bank, projectors = (bank[key] for key in
                ("center_indices", "centers", "rho", "pi", "projectors"))
        if not np.array_equal(q[indices], centers):
            raise ValueError("V70 train-center mismatch")
        x = ((centers - q_mean) / q_scale).astype(np.float64)
        for activation in activations:
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = model_root / system / activation / variant / str(seed)
                    metric = json.loads((folder / "metrics.json").read_text())
                    checkpoint = folder / "checkpoint.pt"
                    if metric["source_hashes"]["checkpoint"] != sha(checkpoint):
                        raise ValueError(f"V70 checkpoint changed: {folder}")
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    model = CalibratedGANR(
                        q.shape[1], output_dim, projectors[projector_index], activation,
                        adapter_scale=config["adapter_scale"],
                        allocation_temperature=config["initial_temperature_by_system"][system])
                    model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                                     weights_only=True)["state_dict"], strict=True)
                    model = model.double().eval()
                    predicted_rho, predicted_pi, effective_pi = [], [], []
                    mod_sq = gate_sq = 0.0
                    with torch.no_grad():
                        for start in range(0, len(x), 128):
                            batch = torch.from_numpy(x[start:start + 128]).double()
                            _, aux = model(batch, return_aux=True, return_diagnostics=True)
                            predicted_rho.append(aux["rho"].numpy())
                            predicted_pi.append(aux["pi"].numpy())
                            effective_pi.append(model.last_diagnostics[0]["effective_pi"].numpy())
                            for diagnostic in model.last_diagnostics:
                                mod_sq += float(diagnostic["modulation"].square().sum())
                                gate_sq += float(diagnostic["base_gate"].square().sum())
                    rho_hat = np.concatenate(predicted_rho)
                    pi_hat = np.concatenate(predicted_pi)
                    pi_effective = np.concatenate(effective_pi)
                    pi_target = (np.full((len(indices), 2), .5) if variant == "allocation_uniform"
                                 else pi_bank[projector_index])
                    rho_constant = rmse(np.full_like(rho_target, rho_target.mean()), rho_target)
                    pi_constant = rmse(np.broadcast_to(pi_target.mean(axis=0), pi_target.shape), pi_target)
                    rows.append({
                        "system": system, "activation": activation,
                        "variant": variant, "seed": seed,
                        "rho_fit_over_constant": rmse(rho_hat, rho_target) / rho_constant,
                        "pi_fit_over_constant": rmse(pi_hat, pi_target) / pi_constant
                        if pi_constant > 1e-12 else None,
                        "pi_target_mean": float(pi_target[:, 0].mean()),
                        "pi_target_sd": float(pi_target[:, 0].std(ddof=1)),
                        "pi_prediction_mean": float(pi_hat[:, 0].mean()),
                        "pi_prediction_sd": float(pi_hat[:, 0].std(ddof=1)),
                        "pi_effective_mean": float(pi_effective[:, 0].mean()),
                        "pi_effective_sd": float(pi_effective[:, 0].std(ddof=1)),
                        "modulation_to_base_rms": math.sqrt(mod_sq / gate_sq),
                        "learned_temperature": metric["learned_temperature"],
                        "validation_mse": metric["validation_mse"],
                        "validation_residual": metric["validation_residual"],
                    })
    if len(rows) != 63:
        raise ValueError("V70 mechanism matrix incomplete")
    summaries = []
    for system, activations in config["systems"].items():
        for activation in activations:
            for variant in config["variants"]:
                part = [row for row in rows if (row["system"], row["activation"],
                                                 row["variant"]) ==
                        (system, activation, variant)]
                summaries.append({"system": system, "activation": activation,
                                  "variant": variant,
                                  **{key + "_mean": statistics.mean(row[key] for row in part)
                                     for key in ("rho_fit_over_constant", "pi_effective_sd",
                                                 "modulation_to_base_rms", "validation_mse",
                                                 "validation_residual", "learned_temperature")},
                                  "pi_fit_over_constant_mean":
                                      statistics.mean(row["pi_fit_over_constant"] for row in part)
                                      if part[0]["pi_fit_over_constant"] is not None else None})
    result = {"status": "LRKZ_V70_TRAIN_CENTER_ONLY_MECHANISM_AUDIT",
              "models": 63, "rows": rows, "summaries": summaries,
              "test_or_holdout_used": False,
              "source_hashes": {"config": sha(config_path),
                                "training_audit": sha(verification_path),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.workspace.resolve(), args.root.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "models": result["models"]}, indent=2))


if __name__ == "__main__":
    main()
