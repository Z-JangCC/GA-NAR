"""Evaluate all 54 frozen V34 IEEE models on new V35 solver inputs."""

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
from rebuttal.run_lrkz_ieee_revised_v34 import ACTIVATIONS, VARIANTS


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_REVISED_GATE_REAL_SOLVER_HOLDOUT_V35" or
            config["status"] != "LOCKED_BEFORE_V35_LABEL_GENERATION" or
            config["system"] != "ieee118_acpf" or config["count"] != 1000 or
            not config["heldout_outcomes_not_used_for_selection"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V35 evaluation protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V35 evaluation output exists: {output}")
    train_config_path = root / config["training_protocol"]
    train_config = json.loads(train_config_path.read_text())
    if train_config["activations"] != ACTIVATIONS or train_config["variants"] != VARIANTS:
        raise ValueError("V34 three-arm coverage changed")
    labels_path = root / "rebuttal_runs/LRKZ_IEEE_REVISED_HOLDOUT_V35/labels.npz"
    labels_summary_path = labels_path.with_name("summary.json")
    labels_summary = json.loads(labels_summary_path.read_text())
    if (labels_summary["status"] != "LRKZ_V35_NEW_IEEE_REAL_SOLVER_LABELS_UNEVALUATED" or
            labels_summary["source_hashes"]["config"] != sha(config_path) or
            labels_summary["source_hashes"]["labels"] != sha(labels_path) or
            not labels_summary["models_frozen_before_holdout_generation"] or
            labels_summary["input_overlap_original"]):
        raise ValueError("V35 labels changed or overlap training")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    dataset_path = root / train_config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
        output_dimension = data["z"].shape[1]
    target_path = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz"
    with np.load(target_path, allow_pickle=False) as targets:
        projectors = targets["projectors"]
    model_root = root / config["model_source"]
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (launch["passed_processes"] != 54 or launch["failed_processes"] != 0 or
            launch["config_sha256"] != sha(train_config_path)):
        raise ValueError("V34 checkpoints were not frozen")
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
                checkpoint_path = folder / "checkpoint.pt"
                metrics_path = folder / "metrics.json"
                metrics = json.loads(metrics_path.read_text())
                if (metrics["status"] != "LRKZ_V34_REVISED_GATE_IEEE_ACTIVE_VALIDATION_ONLY" or
                        metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                        metrics["source_hashes"]["targets"] != sha(target_path) or
                        metrics["test_used_for_selection_or_training"] or
                        metrics["test_evaluation_started"]):
                    raise ValueError(f"V34 checkpoint changed: {activation}/{variant}/{seed}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(q.shape[1], output_dimension, projectors[index],
                                          activation, adapter_scale=train_config["training"]["adapter_scale"])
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
                physical_reduced = pred * z_scale + z_mean
                physical = np.empty((len(q), int(data_output_dimension(removed, retained))))
                physical[:, retained] = physical_reduced
                physical[:, removed] = fixed
                residual = np.asarray([
                    np.linalg.norm(physics.residual(state, parameter)) /
                    math.sqrt(physics.state_dimension)
                    for state, parameter in zip(physical, q)])
                if not np.isfinite(pred).all() or not np.isfinite(residual).all():
                    raise ValueError(f"nonfinite V35 model output: {activation}/{variant}/{seed}")
                out_folder = output / activation / variant / str(seed)
                out_folder.mkdir(parents=True)
                vectors_path = out_folder / "predictions.npz"
                np.savez_compressed(vectors_path, prediction_std=pred,
                                    physical_prediction=physical,
                                    physical_residuals=residual)
                rows.append({"system": "ieee118_acpf", "activation": activation,
                             "variant": variant, "seed": seed, "count": len(q),
                             "mse_std": mse, "nrmse_std": nrmse,
                             "residual_mean": float(residual.mean()),
                             "checkpoint_sha256": sha(checkpoint_path),
                             "training_metrics_sha256": sha(metrics_path),
                             "labels_sha256": sha(labels_path),
                             "prediction_vectors_sha256": sha(vectors_path)})
                print(f"V35 {activation}/{variant}/{seed} complete", flush=True)
    if len(rows) != 54:
        raise ValueError("V35 54-model evaluation incomplete")
    lookup = {(row["activation"], row["variant"], row["seed"]): row for row in rows}
    paired = []
    for activation in ACTIVATIONS:
        for seed in train_config["seeds"]:
            physical = lookup[(activation, "physics_true", seed)]
            for variant in ("projector_random", "allocation_uniform"):
                other = lookup[(activation, variant, seed)]
                paired.append({"activation": activation, "seed": seed,
                               "comparator": variant,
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
        "status": "LRKZ_V35_REVISED_GATE_IEEE_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED",
        "models": len(rows), "activations": 6, "seed_pairs": len(paired),
        "rows": rows, "paired": paired, "summaries": summaries,
        "holdout_used_for_model_selection": False,
        "revised_source_gate_pass": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "labels_summary": sha(labels_summary_path),
                          "model_launch": sha(launch_path), "evaluator_code": sha(Path(__file__))},
        "claim_boundary": "Fresh IEEE holdout for rank-4 independently passed revised geometry bank; all six activations and three matched active-GANR arms. No submitted Appendix J certification is inferred."
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def data_output_dimension(removed: np.ndarray, retained: np.ndarray) -> int:
    return len(removed) + len(retained)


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
