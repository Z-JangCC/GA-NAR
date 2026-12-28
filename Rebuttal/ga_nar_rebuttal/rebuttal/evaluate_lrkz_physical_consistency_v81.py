"""Measure residual tails and local equation-tangent consistency on V80."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.evaluate_lrkz_common_grid_v80 import create_model, source_data
from rebuttal.generate_lrkz_common_grid_v80 import load_system, model_sources
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def percentile_and_tail(residual: np.ndarray, quantile: float,
                        fraction: float) -> tuple[float, float]:
    count = max(1, math.ceil(fraction * len(residual)))
    return (float(np.quantile(residual, quantile)),
            float(np.sort(residual)[-count:].mean()))


def tangent_defect(system, q: np.ndarray, prediction: np.ndarray,
                   dy: np.ndarray, dq: np.ndarray, step: float) -> float:
    fy = (system.residual(prediction + step * dy, q) -
          system.residual(prediction - step * dy, q)) / (2 * step)
    fq = (system.residual(prediction, q + step * dq) -
          system.residual(prediction, q - step * dq)) / (2 * step)
    return float(np.linalg.norm(fy + fq) /
                 (np.linalg.norm(fy) + np.linalg.norm(fq) + 1e-12))


def evaluate(workspace: Path, root: Path, config_path: Path,
             output: Path) -> dict:
    config = json.loads(config_path.read_text())
    common_path = root / config["source_protocol"]
    common = json.loads(common_path.read_text())
    evaluation_path = root / config["source_evaluation"]
    evaluation = json.loads(evaluation_path.read_text())
    verification_path = root / config["source_evaluation_verification"]
    verified = json.loads(verification_path.read_text())
    if (config["protocol_id"] != "LRKZ_TEN_SYSTEM_PHYSICAL_CONSISTENCY_METRICS_V81" or
            config["status"] != "LOCKED_BEFORE_V80_TEST_LABELS_AND_V81_OUTCOMES" or
            common["protocol_id"] != "LRKZ_TEN_SYSTEM_COMMON_GELU_SOFTPLUS_V80" or
            evaluation["status"] != "LRKZ_V80_TEN_SYSTEM_COMMON_GRID_HOLDOUT_COMPLETE" or
            evaluation["models"] != 180 or
            verified["status"] != "PASS_LRKZ_V80_180_MODEL_VECTOR_AND_EQUATION_REPLAY" or
            verified["source_hashes"]["evaluation"] != sha(evaluation_path) or
            config["tangent_test_inputs_per_system"] != 32 or
            config["tangent_directions_per_input"] != 1 or
            config["residual_p95_quantile"] != .95 or
            config["worst_decile_fraction"] != .1 or
            config["tangent_finite_difference_step_standardized_input"] != .005 or
            config["residual_directional_derivative_step"] != .0001 or
            not config["same_samples_directions_thresholds_for_all_arms"] or
            config["test_labels_not_used_for_model_selection"] is not True):
        raise ValueError("V81 physical-consistency protocol or sources invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    original = json.loads((root / common["source_v70_protocol"]).read_text())
    sources = {(system, activation, variant, seed): (cohort, folder)
               for system, activation, variant, seed, cohort, folder in
               model_sources(root, common)}
    row_lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
                  for row in evaluation["rows"]}
    torch.set_num_threads(4)
    rows, probes = [], []
    for system_index, system_name in enumerate(common["systems"]):
        physics = load_system(root, common, system_name)
        label_path = (root / "rebuttal_runs/LRKZ_TEN_SYSTEM_HOLDOUT_V80" /
                      system_name / "labels.npz")
        with np.load(label_path, allow_pickle=False) as data:
            q = data["q"]
        norm, projectors, spec, _, _ = source_data(workspace, root, common,
                                                   system_name)
        x = ((q - norm["q_mean"]) / norm["q_scale"]).astype(np.float32).astype(np.float64)
        indices = np.random.default_rng(
            config["tangent_test_index_seed"] + system_index).choice(
                len(q), size=config["tangent_test_inputs_per_system"], replace=False)
        directions = np.random.default_rng(
            config["tangent_direction_seed"] + system_index).normal(
                size=(len(indices), q.shape[1]))
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        probe_folder = output / system_name
        probe_folder.mkdir(parents=True)
        probe_path = probe_folder / "tangent_probes.npz"
        np.savez_compressed(probe_path, indices=indices, directions=directions)
        probes.append({"system": system_name, "probe_sha256": sha(probe_path),
                       "count": len(indices)})
        for activation in common["activations"]:
            for variant in common["variants"]:
                for seed in common["seeds"]:
                    key = system_name, activation, variant, seed
                    source_row = row_lookup[key]
                    cohort, folder = sources[key]
                    checkpoint_path = folder / "checkpoint.pt"
                    if (source_row["checkpoint_sha256"] != sha(checkpoint_path) or
                            source_row["cohort"] != cohort or
                            source_row["labels_sha256"] != sha(label_path)):
                        raise ValueError(f"V81 checkpoint or label changed: {key}")
                    vector_path = (evaluation_path.parent / system_name / activation /
                                   variant / str(seed) / "predictions.npz")
                    if source_row["vector_sha256"] != sha(vector_path):
                        raise ValueError(f"V81 V80 vector changed: {key}")
                    with np.load(vector_path, allow_pickle=False) as data:
                        physical = data["physical_prediction"]
                        residual = data["physical_residuals"]
                    p95, tail_mean = percentile_and_tail(
                        residual, config["residual_p95_quantile"],
                        config["worst_decile_fraction"])
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    model = create_model(q.shape[1], len(norm["z_mean"]),
                                         projectors[projector_index], activation,
                                         spec, original, system_name)
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    h = config["tangent_finite_difference_step_standardized_input"]
                    with torch.no_grad():
                        x_selected = x[indices]
                        plus = model(torch.from_numpy(x_selected + h * directions).double()).numpy()
                        minus = model(torch.from_numpy(x_selected - h * directions).double()).numpy()
                    dy_reduced = (plus - minus) * norm["z_scale"] / (2 * h)
                    if system_name == "ieee118_acpf":
                        dy = np.zeros((len(indices), physics.state_dimension))
                        dy[:, norm["retained_output_indices"].astype(int)] = dy_reduced
                    else:
                        dy = dy_reduced
                    dq = directions * norm["q_scale"]
                    tangent = np.asarray([
                        tangent_defect(physics, q[index], physical[index],
                                       dy[j], dq[j],
                                       config["residual_directional_derivative_step"])
                        for j, index in enumerate(indices)])
                    if (not np.isfinite(tangent).all() or
                            np.any(tangent < 0) or np.any(tangent > 1 + 1e-6)):
                        raise ValueError(f"V81 tangent metric invalid: {key}")
                    vector_folder = output / system_name / activation / variant / str(seed)
                    vector_folder.mkdir(parents=True)
                    tangent_path = vector_folder / "tangent.npz"
                    np.savez_compressed(tangent_path, indices=indices,
                                        directions=directions, tangent_defects=tangent,
                                        dy=dy, dq=dq)
                    rows.append({"system": system_name, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "cohort": cohort,
                                 "mean_residual": float(residual.mean()),
                                 "residual_p95": p95,
                                 "residual_worst_decile_mean": tail_mean,
                                 "tangent_defect_mean": float(tangent.mean()),
                                 "tangent_defect_p95": float(np.quantile(tangent, .95)),
                                 "mse_std": source_row["mse_std"],
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "prediction_vector_sha256": sha(vector_path),
                                 "probe_sha256": sha(probe_path),
                                 "tangent_vector_sha256": sha(tangent_path)})
                    print(f"V81 {system_name}/{activation}/{variant}/{seed} complete", flush=True)
    if len(rows) != 180:
        raise ValueError("V81 incomplete model matrix")
    setting_summaries, system_summaries = [], []
    metric_keys = ("mean_residual", "residual_p95",
                   "residual_worst_decile_mean", "tangent_defect_mean",
                   "tangent_defect_p95", "mse_std")
    for system in common["systems"]:
        for activation in common["activations"]:
            for variant in common["variants"]:
                part = [row for row in rows if
                        (row["system"], row["activation"], row["variant"]) ==
                        (system, activation, variant)]
                setting_summaries.append({"system": system,
                                          "activation": activation,
                                          "variant": variant,
                                          **{metric: statistics.mean(row[metric] for row in part)
                                             for metric in metric_keys}})
        for variant in common["variants"]:
            part = [row for row in setting_summaries if
                    row["system"] == system and row["variant"] == variant]
            system_summaries.append({"system": system, "variant": variant,
                                     **{metric: statistics.mean(row[metric] for row in part)
                                        for metric in metric_keys}})
    result = {"status": "LRKZ_V81_TEN_SYSTEM_PHYSICAL_CONSISTENCY_COMPLETE",
              "systems": 10, "settings": 20, "models": 180,
              "rows": rows, "setting_summaries": setting_summaries,
              "system_summaries": system_summaries,
              "probes": probes,
              "same_probe_indices_and_directions_all_arms": True,
              "model_selection_used_test_labels": False,
              "source_hashes": {"config": sha(config_path),
                                "common_protocol": sha(common_path),
                                "v80_evaluation": sha(evaluation_path),
                                "v80_verification": sha(verification_path),
                                "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "models": result["models"]}, indent=2))


if __name__ == "__main__":
    main()
