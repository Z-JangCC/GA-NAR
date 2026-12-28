"""Post-V16 diagnostic: replay both previously trained no-aux adapters."""
from __future__ import annotations
import argparse
import json
import math
import statistics
from pathlib import Path
import numpy as np
import torch
from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, system_arrays

MANIFEST = ROOT / "configs/gypj_e06_ieee_capacity_controls_locked_v4.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_projector_target_holdout_locked_v16.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_PROJECTOR_TARGET_HOLDOUT_V16/labels.npz"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_CAPACITY_CONTROLS_V4"
V4_VALIDATION = ROOT / "audits/gypj_e06_ieee_capacity_v4_training_verification.json"
V16_EVALUATION = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_PROJECTOR_TARGET_EVAL_V16/summary.json"
MODES = ("true_projector_no_aux", "random_projector_no_aux")

def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(MANIFEST.read_text())
    quality = json.loads(LABELS.with_name("label_quality.json").read_text())
    validation = json.loads(V4_VALIDATION.read_text())
    factorial = json.loads(V16_EVALUATION.read_text())
    if (manifest["status"] != "LOCKED_E06_IEEE_LOWLABEL_NO_AUX_CAPACITY_V4" or
            manifest["config"]["lambda_rho"] != 0 or manifest["config"]["lambda_pi"] != 0 or
            validation["status"] != "PASS_E06_IEEE_CAPACITY_V4_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            validation["source_hashes"]["manifest"] != sha(MANIFEST) or
            factorial["status"] != "E06_IEEE_PROJECTOR_TARGET_V16_HOLDOUT_EVALUATED_EXPLORATORY" or
            factorial["source_hashes"]["labels"] != sha(LABELS) or
            quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("posthoc no-aux diagnostic evidence differs")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    fixed = raw["fixed_output_values"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    output.mkdir(parents=True)
    rows = []
    for seed in (0, 1, 2):
        for mode in MODES:
            folder = TRAINING / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["manifest_sha256"] != sha(MANIFEST) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"no-aux checkpoint changed: {mode}/{seed}")
            model = make_network("ieee118_acpf",
                                 "physics" if mode == "true_projector_no_aux" else "generic",
                                 seed, raw, projector)
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([model(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                             for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = np.empty((len(q), z.shape[1]), dtype=np.float64)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
            state[:, removed] = fixed
            residual = np.asarray([np.linalg.norm(physical.residual(value, parameter)) /
                                   math.sqrt(physical.state_dimension)
                                   for value, parameter in zip(state, q)])
            vector_dir = output / mode / str(seed)
            vector_dir.mkdir(parents=True)
            vector_file = vector_dir / "vectors.npz"
            np.savez_compressed(vector_file, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"seed": seed, "mode": mode,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vector_file)})
    summaries = {}
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        summaries[mode] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                           "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
                           "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                           "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                           "trainable_parameters": group[0]["trainable_parameters"]}
    paired = []
    for seed in (0, 1, 2):
        group = {row["mode"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed,
                       "physical_minus_random_mse": group[MODES[0]]["standardized_mse"] - group[MODES[1]]["standardized_mse"],
                       "physical_minus_random_residual": group[MODES[0]]["physical_residual_mean"] - group[MODES[1]]["physical_residual_mean"]})
    report = {"status": "E06_IEEE_V16_NOAUX_POSTHOC_DIAGNOSTIC",
              "holdout_count": len(q), "rows": rows, "summaries": summaries, "paired": paired,
              "test_or_holdout_used_for_selection": False,
              "posthoc_after_v16_outcome": True,
              "source_hashes": {"v4_manifest": sha(MANIFEST), "v4_validation": sha(V4_VALIDATION),
                                "v16_evaluation": sha(V16_EVALUATION), "labels": sha(LABELS),
                                "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.out.resolve())
    print(json.dumps({"status": result["status"], "summaries": result["summaries"],
                      "paired": result["paired"]}, indent=2))

if __name__ == "__main__":
    main()
