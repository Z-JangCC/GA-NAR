"""Evaluate 54 frozen scale-0.1 IEEE models on new V37 solver inputs."""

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
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, VARIANTS, BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_MODULATION_SCALE_REAL_SOLVER_HOLDOUT_V37" or
            config["status"] != "LOCKED_BEFORE_V37_LABEL_GENERATION" or
            config["system"] != "ieee118_acpf" or config["count"] != 1000 or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["revised_source_gate_pass"] or config["original_appendix_j_certified"]):
        raise ValueError("V37 evaluation protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V37 evaluation output exists: {output}")
    train_config_path = root / config["training_protocol"]
    train_config = json.loads(train_config_path.read_text())
    if (train_config["activations"] != ACTIVATIONS or train_config["variants"] != VARIANTS or
            train_config["training"] != BUDGET):
        raise ValueError("V36 three-arm budget changed")
    labels_path = root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_V37/labels.npz"
    labels_summary_path = labels_path.with_name("summary.json")
    labels_summary = json.loads(labels_summary_path.read_text())
    if (labels_summary["status"] != "LRKZ_V37_NEW_IEEE_REAL_SOLVER_LABELS_UNEVALUATED" or
            labels_summary["source_hashes"]["config"] != sha(config_path) or
            labels_summary["source_hashes"]["labels"] != sha(labels_path) or
            not labels_summary["models_frozen_before_holdout_generation"] or
            labels_summary["input_overlap_original"]):
        raise ValueError("V37 labels changed or overlap supervised data")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    dataset_path = root / train_config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
        output_dim = data["z"].shape[1]
    target_path = root / train_config["source_targets"]
    with np.load(target_path, allow_pickle=False) as targets:
        projectors = targets["projectors"]
    model_root = root / config["model_source"]
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (launch["passed_processes"] != 54 or launch["failed_processes"] != 0 or
            launch["config_sha256"] != sha(train_config_path)):
        raise ValueError("V36 checkpoints not frozen")
    output.mkdir(parents=True, exist_ok=True)
    physics = make_system("ieee118_acpf")
    x = ((q - q_mean) / q_scale).astype(np.float32)
    target = ((z[:, retained] - z_mean) / z_scale).astype(np.float32)
    torch.set_num_threads(4)
    rows = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in train_config["seeds"]:
                index = seed + 1 if variant == "projector_random" else 0
                folder = model_root / activation / variant / str(seed)
                checkpoint_path, metric_path = folder / "checkpoint.pt", folder / "metrics.json"
                metric = json.loads(metric_path.read_text())
                if (metric["status"] != "LRKZ_V36_IEEE_SCALE_POINT_ONE_ACTIVE_VALIDATION_ONLY" or
                        metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric["source_hashes"]["dataset"] != sha(dataset_path) or
                        metric["source_hashes"]["targets"] != sha(target_path) or
                        metric["test_used_for_selection_or_training"] or
                        metric["test_evaluation_started"]):
                    raise ValueError(f"V36 checkpoint invalid: {activation}/{variant}/{seed}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(q.shape[1], output_dim, projectors[index],
                                          activation, adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                parts = []
                with torch.no_grad():
                    for start in range(0, len(x), 256):
                        parts.append(model(torch.from_numpy(x[start:start + 256]).double()).numpy())
                pred = np.concatenate(parts)
                mse = float(np.mean((pred - target) ** 2))
                nrmse = float(np.sqrt(np.sum((pred - target) ** 2) /
                                       np.sum((target - target.mean(axis=0, keepdims=True)) ** 2)))
                physical = np.empty((len(q), len(retained) + len(removed)))
                physical[:, retained] = pred * z_scale + z_mean
                physical[:, removed] = fixed
                residual = np.asarray([
                    np.linalg.norm(physics.residual(state, parameter)) /
                    math.sqrt(physics.state_dimension)
                    for state, parameter in zip(physical, q)])
                if not np.isfinite(pred).all() or not np.isfinite(residual).all():
                    raise ValueError(f"nonfinite V37 prediction: {activation}/{variant}/{seed}")
                out_folder = output / activation / variant / str(seed)
                out_folder.mkdir(parents=True)
                vectors_path = out_folder / "predictions.npz"
                np.savez_compressed(vectors_path, prediction_std=pred,
                                    physical_prediction=physical, physical_residuals=residual)
                rows.append({"system": "ieee118_acpf", "activation": activation,
                             "variant": variant, "seed": seed, "count": len(q),
                             "mse_std": mse, "nrmse_std": nrmse,
                             "residual_mean": float(residual.mean()),
                             "checkpoint_sha256": sha(checkpoint_path),
                             "training_metrics_sha256": sha(metric_path),
                             "labels_sha256": sha(labels_path),
                             "prediction_vectors_sha256": sha(vectors_path)})
                print(f"V37 {activation}/{variant}/{seed} complete", flush=True)
    if len(rows) != 54:
        raise ValueError("V37 evaluation incomplete")
    lookup = {(row["activation"], row["variant"], row["seed"]): row for row in rows}
    paired = []
    for activation in ACTIVATIONS:
        for seed in train_config["seeds"]:
            physical = lookup[(activation, "physics_true", seed)]
            for variant in ("projector_random", "allocation_uniform"):
                other = lookup[(activation, variant, seed)]
                paired.append({"activation": activation, "seed": seed, "comparator": variant,
                               "control_minus_physical_mse": other["mse_std"] - physical["mse_std"],
                               "control_minus_physical_residual": other["residual_mean"] - physical["residual_mean"]})
    summaries = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            part = [row for row in rows if row["activation"] == activation and row["variant"] == variant]
            summaries.append({"activation": activation, "variant": variant,
                              "mse_mean": statistics.mean(row["mse_std"] for row in part),
                              "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part),
                              "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                              "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in part)})
    result = {
        "status": "LRKZ_V37_SCALE_POINT_ONE_IEEE_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED",
        "models": len(rows), "activations": 6, "seed_pairs": len(paired),
        "rows": rows, "paired": paired, "summaries": summaries,
        "holdout_used_for_model_selection": False,
        "revised_source_gate_pass": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "labels_summary": sha(labels_summary_path),
                          "model_launch": sha(launch_path), "evaluator_code": sha(Path(__file__))},
        "claim_boundary": "Scale-only IEEE active-path intervention at adapter_scale 0.1, with fresh V37 real-solver labels. Compare complete six-activation results with V35; do not pool their holdout values or retroactively certify submitted Appendix J."
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in ("status", "models", "activations", "seed_pairs")}, indent=2))


if __name__ == "__main__":
    main()
