"""Evaluate V23 physical/random/uniform and V30 shuffled controls on V31 inputs."""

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


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    labels_summary_path = root / "rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_V31/summary.json"
    labels_summary = json.loads(labels_summary_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_SHUFFLED_TARGET_EXTERNAL_HOLDOUT_V31" or
            labels_summary["status"] != "LRKZ_V31_NEW_PHYSICAL_HOLDOUT_GENERATED_UNEVALUATED" or
            labels_summary["source_hashes"]["config"] != sha(config_path) or
            labels_summary["models_frozen_before_label_generation"] is not True):
        raise ValueError("V31 labels lack source binding")
    # Re-running is allowed only to regenerate identical prediction vectors;
    # the source checkpoints and holdout labels remain hash-bound below.
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    systems = {"ieee118_acpf": ["relu", "gelu", "swiglu"],
               "kuramoto64": ["relu", "gelu"],
               "nonlinear_heat_fem": ["relu", "softplus"]}
    for system, activations in systems.items():
        labels_path = root / "rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_V31" / system / "labels.npz"
        source = next(row for row in labels_summary["systems"] if row["system"] == system)
        if source["labels_sha256"] != sha(labels_path) or any(item["count"] for item in source["prior_overlap"].values()):
            raise ValueError("V31 labels changed or overlap prior pools")
        with np.load(labels_path, allow_pickle=False) as labels:
            q, z = labels["q"], labels["z"]
        dataset_path = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
                        if system == "ieee118_acpf" else
                        workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz")
        target_path = (root / "rebuttal_runs/E04J_IEEE_EXACT_TARGETS_V8/geometry_targets.npz"
                       if system == "ieee118_acpf" else
                       root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz")
        with np.load(dataset_path, allow_pickle=False) as dataset, np.load(target_path, allow_pickle=False) as target:
            q_mean, q_scale, z_mean, z_scale = (dataset[key] for key in ("q_mean", "q_scale", "z_mean", "z_scale"))
            if system == "ieee118_acpf":
                projector = target["projector"]
            else:
                geometry_meta = json.loads((workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry" / system / "geometry.json").read_text())
                projector = np.asarray(geometry_meta["projector"])
            retained = dataset["retained_output_indices"].astype(int) if system == "ieee118_acpf" else None
            output_dim = len(retained) if retained is not None else dataset["z"].shape[1]
            original_output_dim = int(dataset["original_output_dimension"]) if retained is not None else None
            removed_indices = dataset["removed_output_indices"].astype(int) if retained is not None else None
            fixed_output = dataset["fixed_output_values"] if retained is not None else None
        x = ((q - q_mean) / q_scale).astype(np.float32)
        z_target = z[:, retained] if retained is not None else z
        y = ((z_target - z_mean) / z_scale).astype(np.float32)
        physical = make_system(system)
        for activation in activations:
            for seed in (0, 1, 2):
                variant_paths = {
                    "physics_true": root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23" / system / activation / "physics_true" / str(seed) / "checkpoint.pt",
                    "projector_random": root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23" / system / activation / "projector_random" / str(seed) / "checkpoint.pt",
                    "allocation_uniform": root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23" / system / activation / "allocation_uniform" / str(seed) / "checkpoint.pt",
                    "targets_shuffled": root / "rebuttal_runs/LRKZ_H7_SHUFFLED_TRAIN_V30" / system / activation / "targets_shuffled" / str(seed) / "checkpoint.pt",
                }
                result = {}
                prediction_store = {}
                for variant, checkpoint_path in variant_paths.items():
                    if not checkpoint_path.is_file():
                        raise FileNotFoundError(checkpoint_path)
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    raw_projector = payload["state_dict"]["projector"].numpy().astype(np.float64)
                    eval_values, eval_vectors = np.linalg.eigh((raw_projector + raw_projector.T) / 2)
                    eval_rank = int(round(np.trace(raw_projector)))
                    variant_projector = eval_vectors[:, -eval_rank:] @ eval_vectors[:, -eval_rank:].T
                    model = PaperFaithfulGANR(x.shape[1], output_dim, variant_projector,
                                              activation, adapter_scale=.01)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    predictions = []
                    with torch.no_grad():
                        for start in range(0, len(x), 256):
                            predictions.append(model(torch.from_numpy(x[start:start + 256]).double()).numpy())
                    prediction = np.concatenate(predictions)
                    mse = float(np.mean((prediction - y) ** 2))
                    state = prediction * z_scale + z_mean
                    if retained is not None:
                        full_state = np.empty((len(state), original_output_dim))
                        full_state[:, retained] = state
                        full_state[:, removed_indices] = fixed_output
                        state = full_state
                    residuals = np.asarray([
                        np.linalg.norm(physical.residual(value, parameter)) /
                        math.sqrt(physical.state_dimension)
                        for value, parameter in zip(state, q)])
                    result[variant] = {"mse": mse, "residual": float(residuals.mean()),
                                      "checkpoint_sha256": sha(checkpoint_path)}
                    prediction_store[variant] = (prediction, residuals)
                rows.append({"system": system, "activation": activation, "seed": seed,
                             **{f"{variant}_mse": result[variant]["mse"] for variant in result},
                             **{f"{variant}_residual": result[variant]["residual"] for variant in result},
                             **{f"{variant}_checkpoint_sha256": result[variant]["checkpoint_sha256"] for variant in result},
                             "labels_sha256": sha(labels_path)})
                vector_folder = output / "vectors" / system / activation / str(seed)
                vector_folder.mkdir(parents=True, exist_ok=True)
                vector_path = vector_folder / "predictions.npz"
                np.savez_compressed(vector_path, q=q, z=z,
                                    physics_true_prediction=prediction_store["physics_true"][0],
                                    physics_true_residual=prediction_store["physics_true"][1],
                                    projector_random_prediction=prediction_store["projector_random"][0],
                                    projector_random_residual=prediction_store["projector_random"][1],
                                    allocation_uniform_prediction=prediction_store["allocation_uniform"][0],
                                    allocation_uniform_residual=prediction_store["allocation_uniform"][1],
                                    targets_shuffled_prediction=prediction_store["targets_shuffled"][0],
                                    targets_shuffled_residual=prediction_store["targets_shuffled"][1])
                rows[-1]["prediction_summary_vectors_sha256"] = sha(vector_path)
                print(f"V31 {system}/{activation}/{seed} complete", flush=True)
    if len(rows) != 21:
        raise ValueError("V31 evaluation did not cover all four variants x 7 settings x 3 seeds")
    summaries = []
    for system, activations in systems.items():
        for activation in activations:
            part = [row for row in rows if row["system"] == system and row["activation"] == activation]
            summaries.append({"system": system, "activation": activation, "seeds": 3,
                              **{f"{variant}_mse_mean": statistics.mean(row[f"{variant}_mse"] for row in part)
                                 for variant in ("physics_true", "projector_random", "allocation_uniform", "targets_shuffled")},
                              **{f"{variant}_residual_mean": statistics.mean(row[f"{variant}_residual"] for row in part)
                                 for variant in ("physics_true", "projector_random", "allocation_uniform", "targets_shuffled")}})
    return {"status": "LRKZ_V31_FOUR_VARIANT_NEW_HOLDOUT_EVALUATED",
            "models": len(rows), "settings": 7, "summaries": summaries, "rows": rows,
            "test_used_for_selection": False, "appendix_j_certified": False,
            "claim_boundary": "Four active variants are evaluated on a new V31 real-solver holdout. Physical/random/uniform checkpoints come from V23; shuffled targets come from V30. This is a revised exploratory attribution test, not the submitted Appendix J protocol."}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--workspace", type=Path, required=True); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--config", type=Path, required=True); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = evaluate(args.workspace.resolve(), args.root.resolve(), args.config.resolve(), args.out.resolve()); args.out.parent.mkdir(parents=True, exist_ok=True); (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps({"status": result["status"], "models": result["models"], "settings": result["settings"]}, indent=2))


if __name__ == "__main__": main()
