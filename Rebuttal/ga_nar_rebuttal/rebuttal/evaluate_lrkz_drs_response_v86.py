"""Score every V85 model on shared physical-DRS response curvature."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.evaluate_lrkz_common_grid_v80 import create_model, source_data
from rebuttal.generate_lrkz_common_grid_v80 import source_family
from rebuttal.lrkz_four_activation_sources_v85 import model_sources
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def evaluate(workspace: Path, root: Path, config_path: Path,
             output: Path) -> dict:
    config = json.loads(config_path.read_text())
    v85_path = root / config["source_v85_protocol"]
    v85 = json.loads(v85_path.read_text())
    common = json.loads((root / v85["source_v80_protocol"]).read_text())
    evaluation_path = root / config["source_v85_evaluation"]
    evaluation = json.loads(evaluation_path.read_text())
    audit_path = root / config["source_v85_verification"]
    audit = json.loads(audit_path.read_text())
    if (config["protocol_id"] != "LRKZ_DRS_DIRECTIONAL_RESPONSE_FIDELITY_V86" or
            config["status"] != "LOCKED_BEFORE_V85_TEST_LABELS_AND_V86_OUTCOMES" or
            v85["activations"] != ["relu", "gelu", "softplus", "swiglu"] or
            evaluation["status"] != "LRKZ_V85_TEN_SYSTEM_FOUR_ACTIVATION_HOLDOUT_COMPLETE" or
            evaluation["models"] != 360 or
            audit["status"] != "PASS_LRKZ_V85_360_MODEL_VECTOR_AND_EQUATION_REPLAY" or
            audit["source_hashes"]["evaluation"] != sha(evaluation_path) or
            not config["physical_projector_for_all_arms"] or
            not config["shared_probe_indices_and_directions_all_arms"] or
            config["test_or_holdout_used_for_model_selection"]):
        raise ValueError("V86 frozen directional-response sources invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    original = json.loads((root / common["source_v70_protocol"]).read_text())
    source_rows = {(row["system"], row["activation"], row["variant"], row["seed"]): row
                   for row in evaluation["rows"]}
    rows, probes = [], []
    torch.set_num_threads(4)
    for system in v85["systems"]:
        target_path = root / "rebuttal_runs/LRKZ_DRS_RESPONSE_PROBES_V86" / system / "targets.npz"
        probe_manifest_path = target_path.with_name("manifest.json")
        manifest = json.loads(probe_manifest_path.read_text())
        if (manifest["status"] != "LRKZ_V86_SHARED_PHYSICAL_DRS_PROBES_FROZEN" or
                manifest["source_hashes"]["probe_targets"] != sha(target_path) or
                manifest["physical_targets_used_for_model_selection"]):
            raise ValueError(f"V86 physical probe bank invalid: {system}")
        with np.load(target_path, allow_pickle=False) as data:
            indices = data["indices"].astype(int)
            directions = data["directions"]
            true_curvature = data["true_curvature_std"]
            h = float(data["scale"])
            physical_projector = data["physical_projector"]
        family = source_family(common, system)
        expected_h = (config["original_system_finite_scale"] if family == "original"
                      else config["extension_system_finite_scale"])
        norm, projectors, spec, _, _ = source_data(workspace, root, common, system)
        if (not math.isclose(h, expected_h, rel_tol=0, abs_tol=1e-12) or
                not np.allclose(physical_projector, projectors[0], atol=1e-10, rtol=0) or
                true_curvature.shape != (32, 2, len(norm["z_mean"]))):
            raise ValueError(f"V86 physical DRS or scale changed: {system}")
        label_path = root / "rebuttal_runs/LRKZ_FOUR_ACTIVATION_HOLDOUT_V85" / system / "labels.npz"
        with np.load(label_path, allow_pickle=False) as labels:
            q = labels["q"]
        x = ((q[indices] - norm["q_mean"]) / norm["q_scale"]).astype(np.float32).astype(np.float64)
        probes.append({"system": system, "probe_sha256": sha(target_path),
                       "rank": manifest["rank"], "scale": h,
                       "true_drs_curvature_rms": manifest["true_drs_curvature_rms"],
                       "true_complement_curvature_rms": manifest["true_complement_curvature_rms"]})
        for _, activation, variant, seed, cohort, folder in (
                item for item in model_sources(root, v85) if item[0] == system):
            key = system, activation, variant, seed
            source = source_rows[key]
            checkpoint_path = folder / "checkpoint.pt"
            if (source["cohort"] != cohort or
                    source["checkpoint_sha256"] != sha(checkpoint_path) or
                    source["labels_sha256"] != sha(label_path)):
                raise ValueError(f"V86 model source changed: {key}")
            projector_index = seed + 1 if variant == "projector_random" else 0
            model = create_model(q.shape[1], len(norm["z_mean"]),
                                 projectors[projector_index], activation,
                                 spec, original, system)
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            predicted_curvature = np.empty_like(true_curvature)
            with torch.no_grad():
                x_tensor = torch.from_numpy(x).double()
                center = model(x_tensor).numpy()
                for branch in range(2):
                    direction = directions[:, branch]
                    plus = model(torch.from_numpy(x + h * direction).double()).numpy()
                    minus = model(torch.from_numpy(x - h * direction).double()).numpy()
                    predicted_curvature[:, branch] = (plus - 2 * center + minus) / h**2
            error = predicted_curvature - true_curvature
            drs_rmse = float(np.sqrt(np.mean(error[:, 0] ** 2)))
            complement_rmse = float(np.sqrt(np.mean(error[:, 1] ** 2)))
            vector_path = (evaluation_path.parent / system / activation /
                           variant / str(seed) / "predictions.npz")
            if source["vector_sha256"] != sha(vector_path):
                raise ValueError(f"V86 V85 vector changed: {key}")
            with np.load(vector_path, allow_pickle=False) as vectors:
                residual = vectors["physical_residuals"]
            tail_count = math.ceil(.1 * len(residual))
            output_folder = output / system / activation / variant / str(seed)
            output_folder.mkdir(parents=True)
            curvature_path = output_folder / "curvature.npz"
            np.savez_compressed(curvature_path, indices=indices,
                                predicted_curvature_std=predicted_curvature,
                                true_curvature_std=true_curvature)
            rows.append({"system": system, "activation": activation,
                         "variant": variant, "seed": seed, "cohort": cohort,
                         "drs_curvature_rmse": drs_rmse,
                         "complement_curvature_rmse": complement_rmse,
                         "residual_p95": float(np.quantile(residual, .95)),
                         "residual_worst_decile_mean": float(
                             np.sort(residual)[-tail_count:].mean()),
                         "mean_residual": source["residual_mean"],
                         "mse_std": source["mse_std"],
                         "checkpoint_sha256": sha(checkpoint_path),
                         "probe_sha256": sha(target_path),
                         "prediction_vector_sha256": sha(vector_path),
                         "curvature_vector_sha256": sha(curvature_path)})
            print(f"V86 {system}/{activation}/{variant}/{seed} scored", flush=True)
    if len(rows) != 360:
        raise ValueError("V86 incomplete four-activation metric matrix")
    metrics = ("drs_curvature_rmse", "complement_curvature_rmse",
               "residual_p95", "residual_worst_decile_mean",
               "mean_residual", "mse_std")
    setting_summaries, system_summaries = [], []
    for system in v85["systems"]:
        for activation in v85["activations"]:
            for variant in v85["variants"]:
                part = [row for row in rows if
                        (row["system"], row["activation"], row["variant"]) ==
                        (system, activation, variant)]
                setting_summaries.append({"system": system,
                                          "activation": activation,
                                          "variant": variant,
                                          **{metric: statistics.mean(row[metric] for row in part)
                                             for metric in metrics}})
        for variant in v85["variants"]:
            part = [row for row in setting_summaries if
                    row["system"] == system and row["variant"] == variant]
            system_summaries.append({"system": system,
                                     "variant": variant,
                                     **{metric: statistics.mean(row[metric] for row in part)
                                        for metric in metrics}})
    result = {"status": "LRKZ_V86_PHYSICAL_DRS_RESPONSE_FIDELITY_COMPLETE",
              "systems": 10, "settings": 40, "models": 360,
              "rows": rows, "probes": probes,
              "setting_summaries": setting_summaries,
              "system_summaries": system_summaries,
              "same_physical_projector_and_solver_targets_all_arms": True,
              "model_selection_used_test_targets": False,
              "source_hashes": {"config": sha(config_path),
                                "v85_protocol": sha(v85_path),
                                "v85_evaluation": sha(evaluation_path),
                                "v85_verification": sha(audit_path),
                                "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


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
