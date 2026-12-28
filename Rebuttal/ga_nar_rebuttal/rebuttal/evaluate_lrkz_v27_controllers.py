"""Evaluate frozen V26 controllers and V23/ReLU heads on new V27 targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.train_lrkz_v26_controller_pilot import heads


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hellinger(pred: np.ndarray, target: np.ndarray) -> float:
    return float(.5 * np.mean(np.sum((np.sqrt(pred) - np.sqrt(target)) ** 2, axis=1)))


def evaluate(workspace: Path, root: Path, output: Path) -> dict:
    config_path = root / "configs/lrkz_v27_external_descriptor_confirmation.json"
    controller_config_path = root / "configs/lrkz_v26_controller_pilot.json"
    summary_path = root / "rebuttal_runs/LRKZ_V27_EXTERNAL_GEOMETRY_TARGETS/summary.json"
    config, controller_config, generated = (json.loads(path.read_text()) for path in
                                            (config_path, controller_config_path, summary_path))
    if (generated["status"] != "LRKZ_V27_NEW_EXTERNAL_GEOMETRY_TARGETS_GENERATED_UNEVALUATED" or
            generated["config_sha256"] != sha(config_path) or
            not generated["models_frozen_before_label_generation"] or
            generated["model_evaluation_started"] or config["selection_from_external_results"]):
        raise ValueError("V27 confirmation bank was not frozen before evaluation")
    if (output / "summary.json").is_file():
        raise FileExistsError("V27 controller evaluation already finalized")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for system in config["systems"]:
        target_path = root / "rebuttal_runs/LRKZ_V27_EXTERNAL_GEOMETRY_TARGETS" / system / "targets.npz"
        source_row = next(row for row in generated["systems"] if row["system"] == system)
        if source_row["new_target_sha256"] != sha(target_path) or any(
                entry["count"] for entry in source_row["prior_overlap"].values()):
            raise ValueError("V27 external target source changed or overlaps prior data")
        with np.load(target_path, allow_pickle=False) as bank:
            q, rho, pi, projector = (bank[key] for key in ("q", "rho", "pi", "projector"))
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        old_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
        expanded_path = root / "rebuttal_runs/LRKZ_GEOMETRY_EXPANSION_V26" / system / "targets.npz"
        with np.load(dataset_path, allow_pickle=False) as data:
            x = ((q - data["q_mean"]) / data["q_scale"]).astype(np.float32)
            output_dim = data["z"].shape[1]
        with np.load(old_path, allow_pickle=False) as old, np.load(expanded_path, allow_pickle=False) as expanded:
            rho_train = np.concatenate((old["rho"], expanded["rho"][:1792]))
            pi_train = np.concatenate((old["pi"][0], expanded["pi"][:1792]))
        rho_baseline = float(np.mean((rho_train.mean() - rho) ** 2))
        pi_baseline = hellinger(np.tile(pi_train.mean(axis=0), (len(pi), 1)), pi)
        for seed in controller_config["seeds"]:
            controller_folder = root / config["model_source"] / system / str(seed)
            checkpoint = controller_folder / "checkpoint.pt"
            metrics_path = controller_folder / "metrics.json"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["source_hashes"]["checkpoint"] != sha(checkpoint) or
                    metrics["source_hashes"]["code"] != sha(root / "rebuttal/train_lrkz_v26_controller_pilot.py") or
                    metrics["external_test_used_for_training_or_selection"]):
                raise ValueError("V26 controller source or training boundary changed")
            comparison_checkpoint = root / config["comparison_model_source"] / system / "relu" / "physics_true" / str(seed) / "checkpoint.pt"
            if not comparison_checkpoint.is_file():
                raise FileNotFoundError(comparison_checkpoint)
            predictions = {}
            for label, path in (("expanded", checkpoint), ("prior_v23", comparison_checkpoint)):
                payload = torch.load(path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x.shape[1], output_dim, projector,
                                          "relu", adapter_scale=controller_config["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    predicted_rho, predicted_pi = heads(model, torch.from_numpy(x).double())
                predictions[label] = (predicted_rho.numpy(), predicted_pi.numpy())
            rho_new, pi_new = predictions["expanded"]
            rho_old, pi_old = predictions["prior_v23"]
            folder = output / system / str(seed)
            folder.mkdir(parents=True, exist_ok=True)
            vector_path = folder / "head_predictions.npz"
            np.savez_compressed(vector_path, rho_expanded=rho_new, pi_expanded=pi_new,
                                rho_prior_v23=rho_old, pi_prior_v23=pi_old)
            rows.append({"system": system, "seed": seed,
                         "rho_mse_expanded": float(np.mean((rho_new - rho) ** 2)),
                         "rho_mse_prior_v23": float(np.mean((rho_old - rho) ** 2)),
                         "rho_mse_constant": rho_baseline,
                         "pi_hellinger_expanded": hellinger(pi_new, pi),
                         "pi_hellinger_prior_v23": hellinger(pi_old, pi),
                         "pi_hellinger_constant": pi_baseline,
                         "expanded_checkpoint_sha256": sha(checkpoint),
                         "prior_v23_checkpoint_sha256": sha(comparison_checkpoint),
                         "prediction_vectors_sha256": sha(vector_path),
                         "targets_sha256": sha(target_path)})
    if len(rows) != 6:
        raise ValueError("V27 did not evaluate all six controllers")
    by_system = {}
    for system in config["systems"]:
        subset = [row for row in rows if row["system"] == system]
        by_system[system] = {"models": len(subset),
                             "expanded_rho_beats_constant": sum(row["rho_mse_expanded"] < row["rho_mse_constant"] for row in subset),
                             "expanded_pi_beats_constant": sum(row["pi_hellinger_expanded"] < row["pi_hellinger_constant"] for row in subset),
                             "expanded_rho_beats_prior_v23": sum(row["rho_mse_expanded"] < row["rho_mse_prior_v23"] for row in subset),
                             "expanded_pi_beats_prior_v23": sum(row["pi_hellinger_expanded"] < row["pi_hellinger_prior_v23"] for row in subset),
                             "mean_expanded_rho_ratio_to_constant": statistics.mean(row["rho_mse_expanded"] / row["rho_mse_constant"] for row in subset),
                             "mean_expanded_pi_ratio_to_constant": statistics.mean(row["pi_hellinger_expanded"] / row["pi_hellinger_constant"] for row in subset)}
    report = {"status": "LRKZ_V27_FROZEN_CONTROLLERS_EXTERNAL_TARGETS_EVALUATED",
              "models": len(rows), "rows": rows, "by_system": by_system,
              "external_targets_used_for_selection": False,
              "appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "controller_config": sha(controller_config_path),
                                "target_summary": sha(summary_path),
                                "evaluation_code": sha(Path(__file__))},
              "claim_boundary": "Expanded-data controller-only models are compared against constant train means and frozen V23/ReLU heads on new external physical targets. This does not establish end-to-end GANR MSE improvement or submitted gate certification."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.workspace.resolve(), args.root.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "by_system": report["by_system"]}, indent=2))


if __name__ == "__main__":
    main()
