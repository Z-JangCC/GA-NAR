"""Evaluate all four IEEE arms on one new V41 real-solver holdout."""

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
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, BUDGET


VARIANTS = ["physics_true", "projector_random", "random_quantile_matched", "allocation_uniform"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_QUANTILE_RANDOM_REAL_SOLVER_HOLDOUT_V41" or
            config["status"] != "LOCKED_BEFORE_V41_LABEL_GENERATION" or
            config["system"] != "ieee118_acpf" or config["count"] != 1000 or
            config["reference_variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["new_variant"] != "random_quantile_matched" or
            not config["all_six_activations_and_three_seeds_reported"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V41 four-arm protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V41 evaluation exists: {output}")
    labels_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_HOLDOUT_V41/labels.npz"
    labels_summary_path = labels_path.with_name("summary.json")
    labels_summary = json.loads(labels_summary_path.read_text())
    if (labels_summary["status"] != "LRKZ_V41_NEW_IEEE_QUANTILE_CONTROL_LABELS_UNEVALUATED" or
            labels_summary["source_hashes"]["config"] != sha(config_path) or
            labels_summary["source_hashes"]["labels"] != sha(labels_path) or
            labels_summary["input_overlap_original"] or
            not labels_summary["models_frozen_before_holdout_generation"]):
        raise ValueError("V41 label source changed")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    reference_config_path = root / config["reference_training_protocol"]
    new_config_path = root / config["new_training_protocol"]
    reference_config, new_config = (json.loads(path.read_text()) for path in
                                    (reference_config_path, new_config_path))
    if (reference_config["training"] != BUDGET or new_config["training"] != BUDGET or
            reference_config["activations"] != ACTIVATIONS or new_config["activations"] != ACTIVATIONS):
        raise ValueError("V41 four-arm training budgets differ")
    dataset_path = root / new_config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
        output_dim = data["z"].shape[1]
    source_target_path = root / new_config["source_targets"]
    new_target_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TARGETS_V40/targets.npz"
    with np.load(source_target_path, allow_pickle=False) as source:
        reference_projectors = source["projectors"]
    with np.load(new_target_path, allow_pickle=False) as target_bank:
        matched_projectors = target_bank["projectors"]
    if not np.array_equal(matched_projectors, reference_projectors[1:]):
        raise ValueError("V40 random projectors differ from V36 random arms")
    reference_root = root / config["reference_model_source"]
    new_root = root / config["new_model_source"]
    x = torch.from_numpy(((q - q_mean) / q_scale).astype(np.float32)).double()
    y = ((z[:, retained] - z_mean) / z_scale).astype(np.float32)
    physics = make_system("ieee118_acpf")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rows = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in (0, 1, 2):
                if variant == "random_quantile_matched":
                    folder = new_root / activation / str(seed)
                    projector = matched_projectors[seed]
                    expected_status = "LRKZ_V40_RANDOM_QUANTILE_MATCHED_ACTIVE_VALIDATION_ONLY"
                    target_hash_key, target_hash = "target_bank", sha(new_target_path)
                    test_access_key = "test_used_for_training_or_selection"
                else:
                    folder = reference_root / activation / variant / str(seed)
                    projector = reference_projectors[seed + 1 if variant == "projector_random" else 0]
                    expected_status = "LRKZ_V36_IEEE_SCALE_POINT_ONE_ACTIVE_VALIDATION_ONLY"
                    target_hash_key, target_hash = "targets", sha(source_target_path)
                    test_access_key = "test_used_for_selection_or_training"
                checkpoint_path, metric_path = folder / "checkpoint.pt", folder / "metrics.json"
                metric = json.loads(metric_path.read_text())
                if (metric["status"] != expected_status or
                        metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric["source_hashes"][target_hash_key] != target_hash or
                        metric[test_access_key] or
                        metric["test_evaluation_started"]):
                    raise ValueError(f"V41 frozen checkpoint invalid: {activation}/{variant}/{seed}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(q.shape[1], output_dim, projector, activation,
                                          adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                predictions, allocations = [], []
                with torch.no_grad():
                    for start in range(0, len(x), 256):
                        prediction, aux = model(x[start:start + 256], return_aux=True)
                        predictions.append(prediction.numpy())
                        allocations.append(aux["pi"].numpy())
                pred = np.concatenate(predictions)
                pi_pred = np.concatenate(allocations)
                mse = float(np.mean((pred - y) ** 2))
                physical = np.empty((len(q), len(retained) + len(removed)))
                physical[:, retained] = pred * z_scale + z_mean
                physical[:, removed] = fixed
                residual = np.asarray([
                    np.linalg.norm(physics.residual(state, parameter)) /
                    math.sqrt(physics.state_dimension) for state, parameter in zip(physical, q)])
                if not np.isfinite(pred).all() or not np.isfinite(residual).all():
                    raise ValueError(f"nonfinite V41 prediction: {activation}/{variant}/{seed}")
                out_folder = output / activation / variant / str(seed)
                out_folder.mkdir(parents=True)
                vectors_path = out_folder / "predictions.npz"
                np.savez_compressed(vectors_path, prediction_std=pred,
                                    pi_predicted=pi_pred, physical_prediction=physical,
                                    physical_residuals=residual)
                rows.append({"activation": activation, "variant": variant, "seed": seed,
                             "count": len(q), "mse_std": mse,
                             "residual_mean": float(residual.mean()),
                             "pi_prediction_dominant_sd": float(pi_pred[:, 0].std(ddof=1)),
                             "checkpoint_sha256": sha(checkpoint_path),
                             "training_metrics_sha256": sha(metric_path),
                             "labels_sha256": sha(labels_path),
                             "vectors_sha256": sha(vectors_path)})
                print(f"V41 {activation}/{variant}/{seed} complete", flush=True)
    if len(rows) != 72:
        raise ValueError("V41 four-arm coverage incomplete")
    lookup = {(row["activation"], row["variant"], row["seed"]): row for row in rows}
    paired = []
    for activation in ACTIVATIONS:
        for seed in (0, 1, 2):
            physical = lookup[(activation, "physics_true", seed)]
            for variant in VARIANTS[1:]:
                control = lookup[(activation, variant, seed)]
                paired.append({"activation": activation, "seed": seed,
                               "comparator": variant,
                               "control_minus_physical_mse": control["mse_std"] - physical["mse_std"],
                               "control_minus_physical_residual": control["residual_mean"] - physical["residual_mean"]})
    summaries = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            part = [row for row in rows if row["activation"] == activation and row["variant"] == variant]
            summaries.append({"activation": activation, "variant": variant,
                              "mse_mean": statistics.mean(row["mse_std"] for row in part),
                              "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                              "pi_prediction_dominant_sd_mean": statistics.mean(
                                  row["pi_prediction_dominant_sd"] for row in part)})
    result = {"status": "LRKZ_V41_FOUR_ARM_IEEE_NEW_HOLDOUT_EVALUATED",
              "models": len(rows), "activations": 6, "seed_pairs": len(paired),
              "variants": VARIANTS, "rows": rows, "paired": paired, "summaries": summaries,
              "holdout_used_for_model_selection": False,
              "original_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path), "labels_summary": sha(labels_summary_path),
                                "source_targets": sha(source_target_path),
                                "quantile_targets": sha(new_target_path),
                                "reference_training_config": sha(reference_config_path),
                                "new_training_config": sha(new_config_path),
                                "evaluator_code": sha(Path(__file__))},
              "claim_boundary": "New V41 holdout compares matched active-GANR physical, physical-allocation random, distribution-matched random, and uniform arms. The fourth arm controls train-target marginal distribution but is not an exact physical allocation target for its random projector."}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "models": result["models"]}, indent=2))


if __name__ == "__main__":
    main()
