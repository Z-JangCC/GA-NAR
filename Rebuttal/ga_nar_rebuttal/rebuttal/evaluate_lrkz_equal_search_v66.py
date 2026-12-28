"""Evaluate all 105 validation-selected V65 models on frozen V66 inputs."""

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


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    holdout = json.loads(config_path.read_text())
    training_path = root / holdout["training_protocol"]
    training = json.loads(training_path.read_text())
    label_root = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_HOLDOUT_V66"
    labels_path = label_root / "summary.json"
    labels = json.loads(labels_path.read_text())
    model_root = root / holdout["training_root"]
    selection_path = root / holdout["selection_report"]
    selection = json.loads(selection_path.read_text())
    training_audit_path = root / holdout["training_verification"]
    training_audit = json.loads(training_audit_path.read_text())
    if (holdout["protocol_id"] != "LRKZ_H7_EQUAL_SEARCH_FIVE_ARM_FRESH_HOLDOUT_V66" or
            holdout["status"] != "LOCKED_BEFORE_V65_MODEL_AND_V66_LABEL_OUTCOMES" or
            labels["status"] != "LRKZ_V66_FRESH_REAL_SOLVER_LABELS_UNEVALUATED" or
            labels["source_hashes"]["config"] != sha(config_path) or
            labels["source_hashes"]["selection"] != sha(selection_path) or
            labels["source_hashes"]["training_audit"] != sha(training_audit_path) or
            not labels["models_frozen_before_holdout_generation"] or
            labels["model_evaluation_started"] or
            selection["status"] != "LRKZ_V65_VALIDATION_ONLY_CANDIDATES_SELECTED" or
            selection["test_or_holdout_used_for_selection"] or
            training_audit["status"] != "PASS_LRKZ_V65_140_EQUAL_BUDGET_SEARCH_CHECKPOINTS" or
            training_audit["selected_models"] != 105 or
            training_audit["source_hashes"]["selection"] != sha(selection_path) or
            not holdout["heldout_outcomes_not_used_for_selection"] or
            holdout["original_appendix_j_certified"]):
        raise ValueError("V66 frozen source or holdout invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V66 evaluation exists: {output}")
    torch.set_num_threads(4)
    rows = []
    for system, activations in training["systems"].items():
        label_path = label_root / system / "labels.npz"
        record = next(row for row in labels["systems"] if row["system"] == system)
        if (record["labels_sha256"] != sha(label_path) or
                record["input_overlap_original"] or
                any(row["count"] for row in record["prior_holdout_overlaps"].values())):
            raise ValueError(f"V66 label source or split invalid: {system}")
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        dataset_path, target_path, _ = source_paths(workspace, root, training, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            source = {key: data[key] for key in data.files}
        with np.load(target_path, allow_pickle=False) as bank:
            projectors = bank["projectors"]
        physics = make_system(system)
        x = ((q - source["q_mean"]) / source["q_scale"]).astype(np.float32)
        z_target = (z[:, source["retained_output_indices"].astype(int)]
                    if system == "ieee118_acpf" else z)
        y = ((z_target - source["z_mean"]) / source["z_scale"]).astype(np.float32)
        for activation in activations:
            for variant in training["variants"]:
                candidate = selection["selected_candidates"][f"{system}/{activation}/{variant}"]
                budget = training["candidate_grid"][candidate]
                for seed in training["seeds"]:
                    folder = model_root / system / activation / variant / candidate / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    if (metric["status"] != "LRKZ_V65_EQUAL_SEARCH_VALIDATION_ONLY_CHECKPOINT" or
                            metric["candidate"] != candidate or metric["seed"] != seed or
                            metric["epochs_completed"] != 400 or
                            metric["source_hashes"]["config"] != sha(training_path) or
                            metric["source_hashes"]["dataset"] != sha(dataset_path) or
                            metric["source_hashes"]["targets"] != sha(target_path) or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["test_or_holdout_used_for_training_or_selection"]):
                        raise ValueError(f"V65 selected checkpoint invalid: {folder}")
                    projector_index = (seed + 1 if variant in
                                       ("projector_random", "random_input_conditioning",
                                        "random_uniform_no_physics") else 0)
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model = PaperFaithfulGANR(q.shape[1], y.shape[1],
                                              projectors[projector_index], activation,
                                              adapter_scale=budget["adapter_scale"])
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    with torch.no_grad():
                        pred = np.concatenate([
                            model(torch.from_numpy(x[start:start + 256]).double()).numpy()
                            for start in range(0, len(x), 256)])
                    physical = pred * source["z_scale"] + source["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty((len(q), int(source["original_output_dimension"])))
                        full[:, source["retained_output_indices"].astype(int)] = physical
                        full[:, source["removed_output_indices"].astype(int)] = source["fixed_output_values"]
                        physical = full
                    residual = np.asarray([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if not np.isfinite(pred).all() or not np.isfinite(residual).all():
                        raise ValueError(f"V66 nonfinite model output: {folder}")
                    vector_folder = output / system / activation / variant / str(seed)
                    vector_folder.mkdir(parents=True)
                    vector_path = vector_folder / "predictions.npz"
                    np.savez_compressed(vector_path, prediction_std=pred,
                                        physical_prediction=physical,
                                        physical_residuals=residual)
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed, "candidate": candidate,
                                 "holdout_count": len(q),
                                 "mse_std": float(np.mean((pred - y) ** 2)),
                                 "residual_mean": float(residual.mean()),
                                 "trainable_parameters": metric["trainable_parameters"],
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "training_metrics_sha256": sha(metric_path),
                                 "labels_sha256": sha(label_path),
                                 "prediction_vectors_sha256": sha(vector_path)})
                    print(f"V66 {system}/{activation}/{variant}/{seed} complete", flush=True)
    if len(rows) != 105:
        raise ValueError("V66 complete five-arm model coverage missing")
    lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in rows}
    paired, summaries = [], []
    for system, activations in training["systems"].items():
        for activation in activations:
            for seed in training["seeds"]:
                physical = lookup[(system, activation, "physics_true", seed)]
                capacity = {lookup[(system, activation, variant, seed)]["trainable_parameters"]
                            for variant in training["variants"]}
                if len(capacity) != 1:
                    raise ValueError("V66 selected arm trainable capacity differs")
                for variant in training["variants"][1:]:
                    other = lookup[(system, activation, variant, seed)]
                    paired.append({"system": system, "activation": activation,
                                   "seed": seed, "comparator": variant,
                                   "control_minus_physical_mse": other["mse_std"] - physical["mse_std"],
                                   "control_minus_physical_residual":
                                       other["residual_mean"] - physical["residual_mean"]})
            for variant in training["variants"]:
                part = [lookup[(system, activation, variant, seed)] for seed in training["seeds"]]
                summaries.append({"system": system, "activation": activation,
                                  "variant": variant, "seed_count": 3,
                                  "selected_candidate": selection["selected_candidates"][
                                      f"{system}/{activation}/{variant}"],
                                  "mse_mean": statistics.mean(row["mse_std"] for row in part),
                                  "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part),
                                  "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                                  "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in part)})
    result = {
        "status": "LRKZ_V66_EQUAL_SEARCH_FIVE_ARM_NEW_HOLDOUT_EVALUATED",
        "models": 105, "settings": 7, "variants": training["variants"],
        "paired_rows": len(paired), "rows": rows,
        "paired": paired, "summaries": summaries,
        "model_selection_used_holdout": False,
        "equal_candidate_grid_and_training_budget": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "training_config": sha(training_path),
                          "selection": sha(selection_path),
                          "training_audit": sha(training_audit_path),
                          "label_summary": sha(labels_path),
                          "evaluator_code": sha(Path(__file__))},
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "models": result["models"]},
                     indent=2))


if __name__ == "__main__":
    main()
