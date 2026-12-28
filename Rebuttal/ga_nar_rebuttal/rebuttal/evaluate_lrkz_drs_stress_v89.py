"""Evaluate frozen P/R/U models under shared physical-DRS input stress."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.evaluate_lrkz_common_grid_v80 import create_model, source_data
from rebuttal.generate_lrkz_common_grid_v80 import load_system
from rebuttal.lrkz_four_activation_sources_v85 import model_sources
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def physical_output(prediction: np.ndarray, norm: dict, system: str) -> np.ndarray:
    reduced = prediction * norm["z_scale"] + norm["z_mean"]
    if system != "ieee118_acpf":
        return reduced
    full = np.empty((len(prediction), int(norm["original_output_dimension"])))
    full[:, norm["retained_output_indices"].astype(int)] = reduced
    full[:, norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
    return full


def residuals(physics, states: np.ndarray, parameters: np.ndarray) -> np.ndarray:
    return np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(states, parameters)])


def evaluate(workspace: Path, root: Path, config_path: Path,
             output: Path) -> dict:
    config = json.loads(config_path.read_text())
    v85 = json.loads((root / config["source_v85_protocol"]).read_text())
    common = json.loads((root / v85["source_v80_protocol"]).read_text())
    label_root = root / "rebuttal_runs/LRKZ_DRS_STRESS_HOLDOUT_V89"
    label_summary_path = label_root / "summary.json"
    labels = json.loads(label_summary_path.read_text())
    if (config["protocol_id"] != "LRKZ_DRS_ALIGNED_PHYSICAL_STRESS_V88" or
            config["status"] != "LOCKED_BEFORE_V89_TEST_LABELS_AND_STRESS_OUTCOMES" or
            labels["status"] != "LRKZ_V89_TEN_SYSTEM_FRESH_STRESS_LABELS_UNEVALUATED" or
            labels["models_frozen_before_labels"] != 360 or
            labels["source_hashes"]["config"] != sha(config_path) or
            not config["same_solver_validity_rule_directions_and_input_indices_all_arms"] or
            config["test_or_holdout_used_for_model_selection"]):
        raise ValueError("V89 frozen stress evaluation source invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    frozen = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in labels["frozen_models"]}
    original = json.loads((root / common["source_v70_protocol"]).read_text())
    rows, probes = [], []
    torch.set_num_threads(4)
    for system in config["systems"]:
        physics = load_system(root, common, system)
        label_path = label_root / system / "labels.npz"
        label_record = next(row for row in labels["systems"] if row["system"] == system)
        if (label_record["labels_sha256"] != sha(label_path) or
                label_record["exact_input_overlap"]):
            raise ValueError(f"V89 label source changed: {system}")
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        norm, projectors, spec, _, _ = source_data(workspace, root, common, system)
        target = (z[:, norm["retained_output_indices"].astype(int)]
                  if system == "ieee118_acpf" else z)
        y = ((target - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
        x = ((q - norm["q_mean"]) / norm["q_scale"]).astype(np.float32)
        probe_path = root / "rebuttal_runs/LRKZ_DRS_STRESS_PROBES_V88" / system / "targets.npz"
        manifest = json.loads(probe_path.with_name("manifest.json").read_text())
        if (manifest["status"] != "LRKZ_V88_SHARED_PHYSICAL_DRS_STRESS_PROBES_FROZEN" or
                manifest["source_hashes"]["probe_targets"] != sha(probe_path) or
                manifest["source_hashes"]["v89_labels"] != sha(label_path)):
            raise ValueError(f"V89 shared DRS probe changed: {system}")
        with np.load(probe_path, allow_pickle=False) as data:
            endpoint_q = data["endpoint_q"]
            physical_projector = data["physical_projector"]
        if (endpoint_q.shape != (64, 2, 2, physics.parameter_dimension) or
                not np.allclose(physical_projector, projectors[0], atol=1e-10, rtol=0)):
            raise ValueError(f"V89 physical probe scope invalid: {system}")
        probes.append({"system": system, "probe_sha256": sha(probe_path),
                       "scale": manifest["scale"],
                       "accepted_count": manifest["accepted_count"]})
        for _, activation, variant, seed, cohort, folder in (
                item for item in model_sources(root, v85) if item[0] == system):
            key = system, activation, variant, seed
            checkpoint_path = folder / "checkpoint.pt"
            metric_path = folder / "metrics.json"
            locked = frozen[key]
            if (locked["cohort"] != cohort or
                    locked["checkpoint_sha256"] != sha(checkpoint_path) or
                    locked["metrics_sha256"] != sha(metric_path)):
                raise ValueError(f"V89 model changed since label generation: {key}")
            projector_index = seed + 1 if variant == "projector_random" else 0
            model = create_model(q.shape[1], y.shape[1],
                                 projectors[projector_index], activation,
                                 spec, original, system)
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            with torch.no_grad():
                center_pred = np.concatenate([
                    model(torch.from_numpy(x[start:start + 128]).double()).numpy()
                    for start in range(0, len(x), 128)])
            center_physical = physical_output(center_pred, norm, system)
            center_residual = residuals(physics, center_physical, q)
            stress_pred = np.empty((64, 2, 2, y.shape[1]))
            stress_residual = np.empty((64, 2, 2))
            with torch.no_grad():
                for branch in range(2):
                    for sign in range(2):
                        inputs = endpoint_q[:, branch, sign]
                        standardized = ((inputs - norm["q_mean"]) /
                                        norm["q_scale"]).astype(np.float32)
                        prediction = model(torch.from_numpy(standardized).double()).numpy()
                        stress_pred[:, branch, sign] = prediction
                        physical = physical_output(prediction, norm, system)
                        stress_residual[:, branch, sign] = residuals(
                            physics, physical, inputs)
            if (not np.isfinite(center_pred).all() or
                    not np.isfinite(center_residual).all() or
                    not np.isfinite(stress_residual).all()):
                raise ValueError(f"V89 nonfinite model output: {key}")
            drs = stress_residual[:, 0].ravel()
            complement = stress_residual[:, 1].ravel()
            output_folder = output / system / activation / variant / str(seed)
            output_folder.mkdir(parents=True)
            vector_path = output_folder / "predictions.npz"
            np.savez_compressed(vector_path, center_pred_std=center_pred,
                                center_physical=center_physical,
                                center_residual=center_residual,
                                stress_pred_std=stress_pred,
                                stress_residual=stress_residual)
            rows.append({"system": system, "activation": activation,
                         "variant": variant, "seed": seed, "cohort": cohort,
                         "mse_std": float(np.mean((center_pred - y) ** 2)),
                         "center_residual_mean": float(center_residual.mean()),
                         "center_residual_p95": float(np.quantile(center_residual, .95)),
                         "center_residual_worst_decile": float(
                             np.sort(center_residual)[-math.ceil(.1 * len(center_residual)):].mean()),
                         "drs_stress_residual_mean": float(drs.mean()),
                         "drs_stress_residual_p95": float(np.quantile(drs, .95)),
                         "complement_stress_residual_mean": float(complement.mean()),
                         "complement_stress_residual_p95": float(np.quantile(complement, .95)),
                         "checkpoint_sha256": sha(checkpoint_path),
                         "metrics_sha256": sha(metric_path),
                         "labels_sha256": sha(label_path),
                         "probe_sha256": sha(probe_path),
                         "vector_sha256": sha(vector_path)})
            print(f"V89 {system}/{activation}/{variant}/{seed} scored", flush=True)
    if len(rows) != 360:
        raise ValueError("V89 incomplete four-activation stress matrix")
    metrics = ("mse_std", "center_residual_mean", "center_residual_p95",
               "center_residual_worst_decile", "drs_stress_residual_mean",
               "drs_stress_residual_p95", "complement_stress_residual_mean",
               "complement_stress_residual_p95")
    setting_summaries, system_summaries = [], []
    for system in config["systems"]:
        for activation in config["activations"]:
            for variant in config["variants"]:
                part = [row for row in rows if
                        (row["system"], row["activation"], row["variant"]) ==
                        (system, activation, variant)]
                setting_summaries.append({"system": system,
                                          "activation": activation,
                                          "variant": variant,
                                          **{metric: statistics.mean(row[metric] for row in part)
                                             for metric in metrics}})
        for variant in config["variants"]:
            part = [row for row in setting_summaries if
                    row["system"] == system and row["variant"] == variant]
            system_summaries.append({"system": system, "variant": variant,
                                     **{metric: statistics.mean(row[metric] for row in part)
                                        for metric in metrics}})
    report = {"status": "LRKZ_V89_NEW_HOLDOUT_DRS_STRESS_COMPLETE",
              "systems": 10, "settings": 40, "models": 360,
              "rows": rows, "probes": probes,
              "setting_summaries": setting_summaries,
              "system_summaries": system_summaries,
              "same_physical_drs_probes_all_arms": True,
              "model_selection_used_holdout": False,
              "source_hashes": {"config": sha(config_path),
                                "label_summary": sha(label_summary_path),
                                "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
