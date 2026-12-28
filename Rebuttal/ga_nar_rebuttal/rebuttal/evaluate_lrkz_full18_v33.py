"""Evaluate every frozen V32 arm on the new V33 physical holdout."""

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
from rebuttal.run_lrkz_full18_v32 import SYSTEMS, VARIANTS
from rebuttal.run_lrkz_h7_revised_v23 import load_assets


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_FULL18_REAL_SOLVER_HOLDOUT_V33" or
            config["status"] != "LOCKED_BEFORE_V33_LABEL_GENERATION" or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["all_18_settings_and_seeds_reported"] or
            config["appendix_j_certified"]):
        raise ValueError("V33 evaluation protocol changed")
    v32_path = root / config["training_protocol"]
    v32 = json.loads(v32_path.read_text())
    if (v32["systems"] != SYSTEMS or v32["variants"] != VARIANTS or
            v32["seeds"] != [0, 1, 2]):
        raise ValueError("V32 training coverage changed")
    labels_summary_path = root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/summary.json"
    labels_summary = json.loads(labels_summary_path.read_text())
    model_root = root / config["model_source"]
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (labels_summary["status"] != "LRKZ_FULL18_V33_FRESH_REAL_SOLVER_LABELS_GENERATED_UNEVALUATED" or
            labels_summary["config_sha256"] != sha(config_path) or
            labels_summary["launch_summary_sha256"] != sha(launch_path) or
            launch["passed_processes"] != 162 or launch["failed_processes"] != 0 or
            launch["config_sha256"] != sha(v32_path)):
        raise ValueError("V33 holdout or V32 model provenance incomplete")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V33 evaluation output already exists")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rows = []
    for system, activations in SYSTEMS.items():
        labels_path = root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33" / system / "labels.npz"
        source_row = next(row for row in labels_summary["systems"] if row["system"] == system)
        if sha(labels_path) != source_row["labels_sha256"] or source_row["input_overlap_original"]:
            raise ValueError(f"V33 label hash or split changed: {system}")
        with np.load(labels_path, allow_pickle=False) as labels:
            q, z = labels["q"], labels["z"]
        physical_system = make_system(system)
        for activation in activations:
            for variant in VARIANTS:
                for seed in v32["seeds"]:
                    original, dataset_path, _, _, _, _, projector, _ = load_assets(
                        workspace, root, v32, system, variant, seed)
                    source_folder = model_root / system / activation / variant / str(seed)
                    metric_path = source_folder / "metrics.json"
                    checkpoint_path = source_folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    if (metric["status"] != "V32_ACTIVE_GANR_FULL18_VALIDATION_ONLY_GATE_UNCERTIFIED" or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["source_hashes"]["dataset"] != sha(dataset_path) or
                            metric["source_hashes"]["protocol"] != sha(v32_path) or
                            metric["test_used_for_selection_or_training"] or
                            metric["test_evaluation_started"]):
                        raise ValueError(f"V32 checkpoint invalid: {system}/{activation}/{variant}/{seed}")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model = PaperFaithfulGANR(q.shape[1], original["z"].shape[1], projector,
                                              activation,
                                              adapter_scale=v32["training"]["adapter_scale"])
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    x = ((q - original["q_mean"]) / original["q_scale"]).astype(np.float32)
                    z_target = (z[:, original["retained_output_indices"].astype(int)]
                                if system == "ieee118_acpf" else z)
                    y = ((z_target - original["z_mean"]) / original["z_scale"]).astype(np.float32)
                    pred_parts = []
                    with torch.no_grad():
                        for start in range(0, len(x), 256):
                            pred_parts.append(model(torch.from_numpy(x[start:start + 256]).double()).numpy())
                    pred = np.concatenate(pred_parts)
                    mse = float(np.mean((pred - y) ** 2))
                    nrmse = float(np.sqrt(np.sum((pred - y) ** 2) /
                                           np.sum((y - y.mean(axis=0, keepdims=True)) ** 2)))
                    physical = pred * original["z_scale"] + original["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty((len(q), int(original["original_output_dimension"])))
                        full[:, original["retained_output_indices"].astype(int)] = physical
                        full[:, original["removed_output_indices"].astype(int)] = original["fixed_output_values"]
                        physical = full
                    residuals = np.asarray([
                        np.linalg.norm(physical_system.residual(state, parameter)) /
                        math.sqrt(physical_system.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if not np.isfinite(pred).all() or not np.isfinite(residuals).all():
                        raise ValueError("nonfinite V33 model output")
                    folder = output / system / activation / variant / str(seed)
                    folder.mkdir(parents=True, exist_ok=False)
                    vectors_path = folder / "predictions.npz"
                    np.savez_compressed(vectors_path, prediction_std=pred,
                                        physical_prediction=physical,
                                        physical_residuals=residuals)
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "holdout_count": len(q), "mse_std": mse,
                                 "nrmse_std": nrmse,
                                 "residual_mean": float(residuals.mean()),
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "v32_metrics_sha256": sha(metric_path),
                                 "v33_labels_sha256": sha(labels_path),
                                 "prediction_vectors_sha256": sha(vectors_path)})
                    print(f"V33 {system}/{activation}/{variant}/{seed} complete", flush=True)
    if len(rows) != 162:
        raise ValueError("V33 evaluation did not cover all 162 models")
    lookup = {(r["system"], r["activation"], r["variant"], r["seed"]): r for r in rows}
    paired = []
    for system, activations in SYSTEMS.items():
        for activation in activations:
            for seed in v32["seeds"]:
                physical = lookup[(system, activation, "physics_true", seed)]
                for variant in ("projector_random", "allocation_uniform"):
                    control = lookup[(system, activation, variant, seed)]
                    paired.append({"system": system, "activation": activation,
                                   "seed": seed, "comparator": variant,
                                   "control_minus_physical_mse": control["mse_std"] - physical["mse_std"],
                                   "control_minus_physical_residual": control["residual_mean"] - physical["residual_mean"]})
    summaries = []
    for system, activations in SYSTEMS.items():
        for activation in activations:
            for variant in VARIANTS:
                part = [row for row in rows if (row["system"], row["activation"], row["variant"]) ==
                        (system, activation, variant)]
                summaries.append({"system": system, "activation": activation,
                                  "variant": variant, "seed_count": len(part),
                                  "mse_mean": statistics.mean(row["mse_std"] for row in part),
                                  "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part),
                                  "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                                  "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in part)})
    report = {
        "status": "LRKZ_FULL18_V33_FROZEN_MODELS_FRESH_HOLDOUT_EVALUATED",
        "models": len(rows), "settings": 18, "seed_pairs": len(paired),
        "rows": rows, "paired": paired, "summaries": summaries,
        "model_selection_used_holdout": False,
        "appendix_j_certified": False, "paper_faithful_submitted_claim": False,
        "source_hashes": {"config": sha(config_path),
                          "labels_summary": sha(labels_summary_path),
                          "model_launch": sha(launch_path),
                          "evaluator_code": sha(Path(__file__))},
        "claim_boundary": "Complete 18-setting three-arm active-GANR comparison on fresh real-solver holdout after model freeze. Residual is primary; all adverse cells retained. Original Appendix J remains uncertified."
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in ("status", "models", "settings", "seed_pairs")}, indent=2))


if __name__ == "__main__":
    main()
