"""Evaluate five frozen active-GANR arms on one fresh physical holdout."""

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
from rebuttal.run_lrkz_h7_revised_v23 import load_assets
from rebuttal.run_lrkz_nonphysical_v63 import load_inputs


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    prior_config_path = root / "configs/lrkz_h7_revised_400e_v23.json"
    new_config_path = root / "configs/lrkz_nonphysical_controls_v63.json"
    prior, new = (json.loads(path.read_text()) for path in
                  (prior_config_path, new_config_path))
    label_root = root / "rebuttal_runs/LRKZ_H7_NONPHYSICAL_HOLDOUT_V64"
    label_summary_path = label_root / "summary.json"
    label_summary = json.loads(label_summary_path.read_text())
    new_verify_path = root / "audits/lrkz_nonphysical_v63_training_verification.json"
    new_verified = json.loads(new_verify_path.read_text())
    prior_verify_path = root / "audits/lrkz_h7_v23_verification.json"
    prior_verified = json.loads(prior_verify_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_FIVE_ARM_NO_PHYSICS_HOLDOUT_V64" or
            config["status"] != "LOCKED_BEFORE_V63_MODEL_AND_V64_LABEL_OUTCOMES" or
            config["variants"] != prior["variants"] + new["variants"] or
            new["systems"] != prior["systems"] or new["training"] != prior["training"] or
            label_summary["status"] != "LRKZ_V64_NEW_FIVE_ARM_REAL_SOLVER_LABELS_UNEVALUATED" or
            label_summary["source_hashes"]["config"] != sha(config_path) or
            label_summary["model_evaluation_started"] or
            not label_summary["models_frozen_before_holdout_generation"] or
            new_verified["status"] != "PASS_LRKZ_V63_42_NONPHYSICAL_ACTIVE_CHECKPOINTS" or
            new_verified["source_hashes"]["launch"] !=
                label_summary["source_hashes"]["new_launch"] or
            prior_verified["status"] != "LRKZ_H7_V23_63_RUNS_400E_INDEPENDENTLY_VERIFIED_EXPLORATORY" or
            not config["heldout_outcomes_not_used_for_selection"]):
        raise ValueError("V64 five-arm source or freeze verification invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    old_model_root = root / config["source_frozen_review_controls"]
    new_model_root = root / config["source_nonphysical_models"]
    torch.set_num_threads(4)
    rows = []
    for system, activations in prior["systems"].items():
        label_path = label_root / system / "labels.npz"
        record = next(row for row in label_summary["systems"] if row["system"] == system)
        if (record["labels_sha256"] != sha(label_path) or
                record["input_overlap_original"] or
                any(row["count"] for row in record["prior_holdout_overlaps"].values())):
            raise ValueError(f"V64 label split/source invalid: {system}")
        with np.load(label_path, allow_pickle=False) as labels:
            q, z = labels["q"], labels["z"]
        physics = make_system(system)
        for activation in activations:
            for variant in config["variants"]:
                for seed in prior["seeds"]:
                    if variant in prior["variants"]:
                        original, dataset_path, _, _, _, _, projector, _ = load_assets(
                            workspace, root, prior, system, variant, seed)
                        folder = old_model_root / system / activation / variant / str(seed)
                        expected_status = "V23_REVISED_ACTIVE_GANR_400E_EXPLORATORY_GATE_UNCERTIFIED"
                        metric_source_key = "protocol"
                        protocol_path = prior_config_path
                    else:
                        original, dataset_path, _, projector, _ = load_inputs(
                            workspace, root, prior, system, seed)
                        folder = new_model_root / system / activation / variant / str(seed)
                        expected_status = "LRKZ_V63_NO_PHYSICS_ACTIVE_VALIDATION_ONLY"
                        metric_source_key = "config"
                        protocol_path = new_config_path
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    test_used = (metric["test_used_for_selection"]
                                 if variant in prior["variants"] else
                                 metric["test_used_for_training_or_selection"])
                    if (metric["status"] != expected_status or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["source_hashes"]["dataset"] != sha(dataset_path) or
                            metric["source_hashes"][metric_source_key] != sha(protocol_path) or
                            test_used):
                        raise ValueError(f"V64 checkpoint source invalid: {folder}")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model = PaperFaithfulGANR(q.shape[1], original["z"].shape[1],
                                              projector, activation,
                                              adapter_scale=prior["training"]["adapter_scale"])
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    x = ((q - original["q_mean"]) / original["q_scale"]).astype(np.float32)
                    target_z = (z[:, original["retained_output_indices"].astype(int)]
                                if system == "ieee118_acpf" else z)
                    target = ((target_z - original["z_mean"]) /
                              original["z_scale"]).astype(np.float32)
                    with torch.no_grad():
                        pred = np.concatenate([
                            model(torch.from_numpy(x[start:start + 256]).double()).numpy()
                            for start in range(0, len(x), 256)])
                    physical = pred * original["z_scale"] + original["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty((len(q), int(original["original_output_dimension"])))
                        full[:, original["retained_output_indices"].astype(int)] = physical
                        full[:, original["removed_output_indices"].astype(int)] = original["fixed_output_values"]
                        physical = full
                    residual = np.asarray([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if not np.isfinite(pred).all() or not np.isfinite(residual).all():
                        raise ValueError(f"V64 nonfinite prediction: {folder}")
                    vector_folder = output / system / activation / variant / str(seed)
                    vector_folder.mkdir(parents=True)
                    vector_path = vector_folder / "predictions.npz"
                    np.savez_compressed(vector_path, prediction_std=pred,
                                        physical_prediction=physical,
                                        physical_residuals=residual)
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "holdout_count": len(q),
                                 "mse_std": float(np.mean((pred - target) ** 2)),
                                 "residual_mean": float(residual.mean()),
                                 "trainable_parameters": metric["trainable_parameters"],
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "training_metrics_sha256": sha(metric_path),
                                 "labels_sha256": sha(label_path),
                                 "prediction_vectors_sha256": sha(vector_path)})
                    print(f"V64 {system}/{activation}/{variant}/{seed} complete", flush=True)
    if len(rows) != 105:
        raise ValueError("V64 five-arm model coverage incomplete")
    lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in rows}
    paired = []
    for system, activations in prior["systems"].items():
        for activation in activations:
            for seed in prior["seeds"]:
                physical = lookup[(system, activation, "physics_true", seed)]
                capacity = {lookup[(system, activation, variant, seed)]["trainable_parameters"]
                            for variant in config["variants"]}
                if len(capacity) != 1:
                    raise ValueError("V64 five-arm trainable capacity differs")
                for variant in config["variants"][1:]:
                    other = lookup[(system, activation, variant, seed)]
                    paired.append({"system": system, "activation": activation,
                                   "seed": seed, "comparator": variant,
                                   "control_minus_physical_mse": other["mse_std"] - physical["mse_std"],
                                   "control_minus_physical_residual":
                                       other["residual_mean"] - physical["residual_mean"]})
    summaries = []
    for system, activations in prior["systems"].items():
        for activation in activations:
            for variant in config["variants"]:
                part = [lookup[(system, activation, variant, seed)] for seed in prior["seeds"]]
                summaries.append({"system": system, "activation": activation,
                                  "variant": variant, "seed_count": len(part),
                                  "mse_mean": statistics.mean(row["mse_std"] for row in part),
                                  "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part),
                                  "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                                  "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in part)})
    result = {
        "status": "LRKZ_V64_FIVE_ARM_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED",
        "models": len(rows), "settings": 7, "variants": config["variants"],
        "paired_rows": len(paired), "rows": rows, "paired": paired,
        "summaries": summaries,
        "model_selection_used_holdout": False,
        "reviewer_specified_controls_retained": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "label_summary": sha(label_summary_path),
                          "new_training_verification": sha(new_verify_path),
                          "prior_training_verification": sha(prior_verify_path),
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
