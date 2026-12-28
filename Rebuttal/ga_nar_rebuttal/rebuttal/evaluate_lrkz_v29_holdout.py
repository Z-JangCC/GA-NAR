"""Compare frozen V28 physics pilot with V23 physics arm on V29 inputs."""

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
    if (config["protocol_id"] != "LRKZ_V29_NEW_REAL_SOLVER_END_TO_END_CONFIRMATION" or
            config["status"] != "LOCKED_BEFORE_V28_MODEL_COMPLETION_AND_V29_LABELS" or
            config["selection_from_holdout"] or config["appendix_j_certified"]):
        raise ValueError("V29 evaluation protocol changed")
    summary_path = root / "rebuttal_runs/LRKZ_V29_REAL_SOLVER_HOLDOUT/summary.json"
    generated = json.loads(summary_path.read_text())
    if (generated["status"] != "LRKZ_V29_NEW_REAL_SOLVER_HOLDOUT_GENERATED_UNEVALUATED" or
            generated["source_hashes"]["config"] != sha(config_path) or
            not generated["models_frozen_before_label_generation"] or
            generated["model_evaluation_started"]):
        raise ValueError("V29 holdout lacks pre-evaluation source binding")
    if (output / "summary.json").is_file():
        raise FileExistsError("V29 evaluation already finalized")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for system, activations in config["systems"].items():
        label_path = root / "rebuttal_runs/LRKZ_V29_REAL_SOLVER_HOLDOUT" / system / "labels.npz"
        source = next(item for item in generated["systems"] if item["system"] == system)
        if source["labels_sha256"] != sha(label_path) or any(
                prior["count"] for prior in source["prior_input_overlap"].values()):
            raise ValueError("V29 labels changed or overlap earlier pools")
        with np.load(label_path, allow_pickle=False) as labels:
            q, z = labels["q"], labels["z"]
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        target_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
        with np.load(dataset_path, allow_pickle=False) as source_data:
            q_mean, q_scale = source_data["q_mean"], source_data["q_scale"]
            z_mean, z_scale = source_data["z_mean"], source_data["z_scale"]
        with np.load(target_path, allow_pickle=False) as target:
            projector = target["projectors"][0]
        x = ((q - q_mean) / q_scale).astype(np.float32)
        y = ((z - z_mean) / z_scale).astype(np.float32)
        physical = make_system(system)
        for activation in activations:
            for seed in (0, 1, 2):
                group = {}
                for variant, relative in (
                    ("expanded_v28", Path(config["candidate_source"]) / system / activation / str(seed)),
                    ("original_v23", Path(config["comparison_source"]) / system / activation / "physics_true" / str(seed))):
                    checkpoint_path = root / relative / "checkpoint.pt"
                    metrics_path = root / relative / "metrics.json"
                    metrics = json.loads(metrics_path.read_text())
                    if metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path):
                        raise ValueError("V29 frozen model checkpoint hash changed")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model = PaperFaithfulGANR(x.shape[1], y.shape[1], projector,
                                              activation, adapter_scale=.01)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    preds = []
                    with torch.no_grad():
                        for start in range(0, len(x), 256):
                            preds.append(model(torch.from_numpy(x[start:start + 256]).double()).numpy())
                    prediction = np.concatenate(preds)
                    mse = float(np.mean((prediction - y) ** 2))
                    state = prediction * z_scale + z_mean
                    residuals = np.asarray([
                        np.linalg.norm(physical.residual(value, parameter)) /
                        math.sqrt(physical.state_dimension)
                        for value, parameter in zip(state, q)])
                    folder = output / system / activation / str(seed)
                    folder.mkdir(parents=True, exist_ok=True)
                    vector_path = folder / f"{variant}_predictions.npz"
                    np.savez_compressed(vector_path, prediction_std=prediction,
                                        physical_prediction=state,
                                        physical_residuals=residuals)
                    group[variant] = {"mse": mse, "residual": float(residuals.mean()),
                                      "checkpoint_sha256": sha(checkpoint_path),
                                      "metrics_sha256": sha(metrics_path),
                                      "vectors_sha256": sha(vector_path)}
                rows.append({"system": system, "activation": activation,
                             "seed": seed,
                             "v28_mse": group["expanded_v28"]["mse"],
                             "v23_mse": group["original_v23"]["mse"],
                             "v28_minus_v23_mse": group["expanded_v28"]["mse"] - group["original_v23"]["mse"],
                             "v28_residual": group["expanded_v28"]["residual"],
                             "v23_residual": group["original_v23"]["residual"],
                             "v28_minus_v23_residual": group["expanded_v28"]["residual"] - group["original_v23"]["residual"],
                             "v28_checkpoint_sha256": group["expanded_v28"]["checkpoint_sha256"],
                             "v23_checkpoint_sha256": group["original_v23"]["checkpoint_sha256"],
                             "v28_vectors_sha256": group["expanded_v28"]["vectors_sha256"],
                             "v23_vectors_sha256": group["original_v23"]["vectors_sha256"],
                             "labels_sha256": sha(label_path)})
                print(f"V29 {system}/{activation}/{seed} complete", flush=True)
    if len(rows) != 12:
        raise ValueError("V29 evaluation missing a paired model")
    by_setting = []
    for system, activations in config["systems"].items():
        for activation in activations:
            part = [row for row in rows if row["system"] == system and row["activation"] == activation]
            by_setting.append({"system": system, "activation": activation,
                               "seeds": len(part),
                               "v28_mse_mean": statistics.mean(row["v28_mse"] for row in part),
                               "v23_mse_mean": statistics.mean(row["v23_mse"] for row in part),
                               "v28_residual_mean": statistics.mean(row["v28_residual"] for row in part),
                               "v23_residual_mean": statistics.mean(row["v23_residual"] for row in part),
                               "v28_mse_seed_wins": sum(row["v28_minus_v23_mse"] < 0 for row in part),
                               "v28_residual_seed_wins": sum(row["v28_minus_v23_residual"] < 0 for row in part)})
    report = {"status": "LRKZ_V29_FROZEN_PHYSICS_MODELS_NEW_HOLDOUT_EVALUATED",
              "paired_models": len(rows), "settings": len(by_setting),
              "rows": rows, "by_setting": by_setting,
              "holdout_used_for_selection": False,
              "causal_attribution_claim_allowed": False,
              "appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "holdout_summary": sha(summary_path),
                                "evaluation_code": sha(Path(__file__))},
              "claim_boundary": "Physics-only end-to-end V28 development versus prior V23 physics arm on fresh V29 real-solver inputs. Different geometry budgets, controller initialization and auxiliary weights prevent attribution to a single factor; no random/uniform V28 controls yet."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "settings": report["settings"]}, indent=2))


if __name__ == "__main__":
    main()
