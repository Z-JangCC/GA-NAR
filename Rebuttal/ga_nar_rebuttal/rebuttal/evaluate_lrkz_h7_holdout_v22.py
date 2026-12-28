"""Evaluate 63 frozen V21 models on new real-solver V22 inputs."""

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
from rebuttal.run_lrkz_h7_revised_v21 import load_assets


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_REAL_SOLVER_HOLDOUT_V22" or
            config["status"] != "LOCKED_BEFORE_NEW_HOLDOUT_LABELS" or
            config["count_per_system"] != 1000 or
            not config["models_frozen_before_holdout_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            config["appendix_j_certified"]):
        raise ValueError("V22 evaluation protocol changed")
    summary_path = root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22/summary.json"
    summary = json.loads(summary_path.read_text())
    v21_config_path = root / "configs/lrkz_h7_revised_target_protocol_v21.json"
    v21 = json.loads(v21_config_path.read_text())
    model_root = root / config["model_source"]
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (summary["status"] != "LRKZ_H7_V22_NEW_REAL_SOLVER_HOLDOUT_GENERATED_UNEVALUATED" or
            summary["config_sha256"] != sha(config_path) or
            summary["launch_summary_sha256"] != sha(launch_path) or
            launch["passed_processes"] != 63 or launch["failed_processes"] != 0 or
            v21["systems"] != {"ieee118_acpf": ["relu", "gelu", "swiglu"],
                               "kuramoto64": ["relu", "gelu"],
                               "nonlinear_heat_fem": ["relu", "softplus"]}):
        raise ValueError("V21 models or V22 labels lack required provenance")
    if (output / "summary.json").exists():
        raise FileExistsError("V22 evaluation is already finalized")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for system, activations in v21["systems"].items():
        labels_path = root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22" / system / "labels.npz"
        source_row = next(row for row in summary["systems"] if row["system"] == system)
        if sha(labels_path) != source_row["labels_sha256"] or source_row["input_overlap_original"]:
            raise ValueError(f"V22 {system} labels changed or overlapped")
        with np.load(labels_path, allow_pickle=False) as labels:
            q, z = labels["q"], labels["z"]
            label_residuals = labels["physical_residuals"]
        if label_residuals.max() > config["physical_residual_max"]:
            raise ValueError(f"V22 {system} labels are not valid physical solutions")
        for activation in activations:
            for variant in v21["variants"]:
                for seed in v21["seeds"]:
                    original, dataset_path, centers, center_ids, rho, pi, projector, target_sources = load_assets(
                        workspace, root, v21, system, variant, seed)
                    source_folder = model_root / system / activation / variant / str(seed)
                    metric_path = source_folder / "metrics.json"
                    checkpoint_path = source_folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    if (metric["status"] != "V21_REVISED_ACTIVE_GANR_EXPLORATORY_GATE_UNCERTIFIED" or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["source_hashes"]["dataset"] != sha(dataset_path) or
                            metric["test_used_for_selection"]):
                        raise ValueError(f"V21 {system}/{activation}/{variant}/{seed} checkpoint changed")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model = PaperFaithfulGANR(q.shape[1], original["z"].shape[1], projector,
                                              activation,
                                              adapter_scale=v21["training"]["adapter_scale"])
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    x = ((q - original["q_mean"]) / original["q_scale"]).astype(np.float32)
                    z_target = (z[:, original["retained_output_indices"].astype(int)]
                                if system == "ieee118_acpf" else z)
                    y = ((z_target - original["z_mean"]) / original["z_scale"]).astype(np.float32)
                    predictions = []
                    with torch.no_grad():
                        for start in range(0, len(x), 256):
                            predictions.append(model(torch.from_numpy(x[start:start + 256]).double()).numpy())
                    pred = np.concatenate(predictions)
                    mse = float(np.mean((pred - y) ** 2))
                    physical = pred * original["z_scale"] + original["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty((len(q), int(original["original_output_dimension"])))
                        full[:, original["retained_output_indices"].astype(int)] = physical
                        full[:, original["removed_output_indices"].astype(int)] = original["fixed_output_values"]
                        physical = full
                    physical_system = make_system(system)
                    residuals = np.asarray([
                        np.linalg.norm(physical_system.residual(state, parameter)) /
                        math.sqrt(physical_system.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if not np.isfinite(pred).all() or not np.isfinite(residuals).all():
                        raise ValueError("nonfinite V22 model output")
                    folder = output / system / activation / variant / str(seed)
                    folder.mkdir(parents=True, exist_ok=False)
                    vectors_path = folder / "predictions.npz"
                    np.savez_compressed(vectors_path, prediction_std=pred,
                                        physical_prediction=physical,
                                        physical_residuals=residuals)
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "holdout_count": len(q), "mse_std": mse,
                                 "residual_mean": float(residuals.mean()),
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "v21_metrics_sha256": sha(metric_path),
                                 "v22_labels_sha256": sha(labels_path),
                                 "prediction_vectors_sha256": sha(vectors_path)})
                    print(f"V22 {system}/{activation}/{variant}/{seed} complete", flush=True)
    if len(rows) != 63:
        raise ValueError("V22 evaluation did not cover all 63 models")
    lookup = {(r["system"], r["activation"], r["variant"], r["seed"]): r for r in rows}
    paired = []
    for system, activations in v21["systems"].items():
        for activation in activations:
            for seed in v21["seeds"]:
                base = lookup[(system, activation, "physics_true", seed)]
                for variant in ("projector_random", "allocation_uniform"):
                    other = lookup[(system, activation, variant, seed)]
                    paired.append({"system": system, "activation": activation,
                                   "seed": seed, "comparator": variant,
                                   "comparator_minus_physical_mse": other["mse_std"] - base["mse_std"],
                                   "comparator_minus_physical_residual": other["residual_mean"] - base["residual_mean"]})
    summaries = []
    for system, activations in v21["systems"].items():
        for activation in activations:
            for variant in v21["variants"]:
                part = [r for r in rows if (r["system"], r["activation"], r["variant"]) ==
                        (system, activation, variant)]
                summaries.append({"system": system, "activation": activation,
                                  "variant": variant, "seed_count": len(part),
                                  "mse_mean": statistics.mean(r["mse_std"] for r in part),
                                  "mse_sample_sd": statistics.stdev(r["mse_std"] for r in part),
                                  "residual_mean": statistics.mean(r["residual_mean"] for r in part),
                                  "residual_sample_sd": statistics.stdev(r["residual_mean"] for r in part)})
    report = {"status": "LRKZ_H7_V22_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED",
              "models": len(rows), "settings": 7, "seed_pairs": len(paired),
              "rows": rows, "paired": paired, "summaries": summaries,
              "model_selection_used_holdout": False,
              "appendix_j_certified": False,
              "paper_faithful_submitted_claim": False,
              "source_hashes": {"config": sha(config_path),
                                "labels_summary": sha(summary_path),
                                "model_launch": sha(launch_path),
                                "evaluator_code": sha(Path(__file__))},
              "claim_boundary": "Independent real-solver holdout for frozen V21 models. No hyperparameter or checkpoint selection uses these outcomes; the revised protocol remains distinct from submitted Appendix H and Appendix J is not certified."}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.workspace.resolve(), args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({key: report[key] for key in ("status", "models", "settings", "seed_pairs")}, indent=2))


if __name__ == "__main__":
    main()
