"""Evaluate all frozen V51 Heat controls on the new V52 solver holdout."""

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
from rebuttal.run_lrkz_heat_revised_v51 import ACTIVATIONS, VARIANTS, BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(workspace: Path, root: Path, output: Path) -> dict:
    config_path = root / "configs/lrkz_heat_revised_holdout_v52.json"
    train_config_path = root / "configs/lrkz_heat_revised_gate_targets_v51.json"
    label_root = root / "rebuttal_runs/LRKZ_HEAT_REVISED_HOLDOUT_V52"
    label_path = label_root / "labels.npz"
    label_summary_path = label_root / "summary.json"
    target_path = root / "rebuttal_runs/LRKZ_HEAT_REVISED_TARGETS_V51/targets.npz"
    model_root = root / "rebuttal_runs/LRKZ_HEAT_REVISED_TRAIN_V51"
    training_audit_path = root / "audits/lrkz_heat_revised_v51_training_verification.json"
    config, train_config, labels, training_audit = (
        json.loads(path.read_text()) for path in
        (config_path, train_config_path, label_summary_path, training_audit_path))
    if (config["status"] != "LOCKED_BEFORE_V51_MODEL_COMPLETION_AND_V52_LABELS" or
            config["activations"] != ACTIVATIONS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or
            train_config["training"] != BUDGET or
            labels["status"] != "LRKZ_V52_NEW_HEAT_REAL_SOLVER_LABELS_UNEVALUATED" or
            labels["source_hashes"]["labels"] != sha(label_path) or
            labels["source_hashes"]["config"] != sha(config_path) or
            labels["source_hashes"]["training_config"] != sha(train_config_path) or
            not labels["models_frozen_before_holdout_generation"] or
            labels["model_evaluation_started"] or
            training_audit["status"] != "PASS_LRKZ_V51_54_ACTIVE_HEAT_RANK3_CHECKPOINTS" or
            training_audit["jobs"] != 54 or
            training_audit["source_hashes"]["config"] != sha(train_config_path) or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["revised_source_numeric_gate_pass"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V52 frozen holdout or V51 source invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V52 evaluation already exists: {output}")
    dataset_path = (workspace / train_config["source_release"] / "data_store/processed" /
                    config["system"] / "dataset.npz")
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, z_mean, z_scale = (
            data[name] for name in ("q_mean", "q_scale", "z_mean", "z_scale"))
    with np.load(label_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
    with np.load(target_path, allow_pickle=False) as data:
        projectors = data["projectors"]
    if q.shape != (1000, 16) or z.shape[0] != len(q) or projectors.shape != (4, 16, 16):
        raise ValueError("V52 holdout or projector bank shape invalid")
    system = make_system(config["system"])
    target = ((z - z_mean) / z_scale).astype(np.float32)
    x = ((q - q_mean) / q_scale).astype(np.float32)
    torch.set_num_threads(4)
    rows = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in config["seeds"]:
                folder = model_root / activation / variant / str(seed)
                metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                metric = json.loads(metric_path.read_text())
                if (metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric["source_hashes"]["dataset"] != sha(dataset_path) or
                        metric["source_hashes"]["targets"] != sha(target_path) or
                        metric["source_hashes"]["config"] != sha(train_config_path) or
                        metric["test_used_for_training_or_selection"] or
                        metric["test_evaluation_started"] or
                        (metric["activation"], metric["variant"], metric["seed"]) !=
                        (activation, variant, seed)):
                    raise ValueError(f"V51 checkpoint source invalid: {folder}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                projector = projectors[seed + 1 if variant == "projector_random" else 0]
                model = PaperFaithfulGANR(16, z.shape[1], projector, activation,
                                          adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    pred = np.concatenate([
                        model(torch.from_numpy(x[start:start + 256]).double()).numpy()
                        for start in range(0, len(x), 256)])
                physical = pred * z_scale + z_mean
                residual = np.asarray([
                    np.linalg.norm(system.residual(state, parameter)) /
                    math.sqrt(system.state_dimension)
                    for state, parameter in zip(physical, q)])
                if not np.isfinite(pred).all() or not np.isfinite(residual).all():
                    raise ValueError(f"nonfinite V52 prediction: {folder}")
                vector_dir = output / activation / variant / str(seed)
                vector_dir.mkdir(parents=True, exist_ok=False)
                vector_path = vector_dir / "predictions.npz"
                np.savez_compressed(vector_path, prediction_std=pred,
                                    physical_prediction=physical,
                                    physical_residuals=residual)
                mse = float(np.mean((pred - target) ** 2))
                nrmse = float(np.sqrt(np.sum((pred - target) ** 2) /
                                       np.sum((target - target.mean(0, keepdims=True)) ** 2)))
                rows.append({"activation": activation, "variant": variant, "seed": seed,
                             "holdout_count": len(q), "mse_std": mse, "nrmse_std": nrmse,
                             "residual_mean": float(residual.mean()),
                             "checkpoint_sha256": sha(checkpoint_path),
                             "training_metrics_sha256": sha(metric_path),
                             "labels_sha256": sha(label_path),
                             "prediction_vectors_sha256": sha(vector_path)})
                print(f"V52 {activation}/{variant}/{seed} complete", flush=True)
    if len(rows) != 54:
        raise ValueError("V52 model matrix incomplete")
    lookup = {(r["activation"], r["variant"], r["seed"]): r for r in rows}
    paired = []
    for activation in ACTIVATIONS:
        for seed in config["seeds"]:
            physical = lookup[(activation, "physics_true", seed)]
            for comparator in VARIANTS[1:]:
                control = lookup[(activation, comparator, seed)]
                paired.append({"activation": activation, "seed": seed,
                               "comparator": comparator,
                               "control_minus_physical_mse": control["mse_std"] - physical["mse_std"],
                               "control_minus_physical_residual":
                                   control["residual_mean"] - physical["residual_mean"]})
    summaries = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            part = [lookup[(activation, variant, seed)] for seed in config["seeds"]]
            summaries.append({"activation": activation, "variant": variant,
                              "seed_count": len(part),
                              "mse_mean": statistics.mean(row["mse_std"] for row in part),
                              "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part),
                              "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                              "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in part)})
    report = {
        "status": "LRKZ_V52_HEAT_RANK3_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED",
        "models": len(rows), "settings": len(ACTIVATIONS), "paired_rows": len(paired),
        "rows": rows, "paired": paired, "summaries": summaries,
        "model_selection_used_holdout": False,
        "revised_source_numeric_gate_pass": True,
        "original_appendix_j_certified": False,
        "paper_faithful_submitted_claim": False,
        "source_hashes": {"config": sha(config_path), "train_config": sha(train_config_path),
                          "labels": sha(label_path), "labels_summary": sha(label_summary_path),
                          "training_audit": sha(training_audit_path),
                          "targets": sha(target_path), "dataset": sha(dataset_path),
                          "evaluator_code": sha(Path(__file__))},
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.workspace.resolve(), args.root.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "models", "settings", "paired_rows")}, indent=2))


if __name__ == "__main__":
    main()
