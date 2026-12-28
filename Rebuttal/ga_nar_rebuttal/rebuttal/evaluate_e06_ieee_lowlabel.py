"""One-time real-solver holdout evaluation of both prelocked low-label cohorts."""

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


def evaluate(manifest_path: Path, training: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] not in ("LOCKED_E06_IEEE_LOWLABEL_SAME_BACKBONE_MATRIX",
                                  "LOCKED_E06_IEEE_LOWLABEL_STEP_MATCHED_V2",
                                  "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3"):
        raise ValueError("low-label training cohort is not prelocked")
    indices_path = (ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
                    if manifest["status"] == "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3"
                    else ROOT / "configs/gypj_e06_ieee_lowlabel_indices_v1.npz")
    if manifest["source_hashes"]["indices"] != sha(indices_path):
        raise ValueError("locked low-label training subset changed")
    holdout_manifest_path = ROOT / "configs/gypj_e06_ieee_lowlabel_holdout_locked_v1.json"
    labels_path = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_HOLDOUT_V1/labels.npz"
    quality_path = labels_path.with_name("label_quality.json")
    holdout_lock = json.loads(holdout_manifest_path.read_text())
    quality = json.loads(quality_path.read_text())
    if (holdout_lock["status"] != "LOCKED_IEEE_LOWLABEL_PHYSICAL_HOLDOUT_UNEVALUATED" or
            quality["status"] != "LOWLABEL_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(holdout_manifest_path) or
            quality["labels_sha256"] != sha(labels_path) or
            quality["model_evaluation_started"] or any(quality["exact_input_overlaps"].values())):
        raise ValueError("independent low-label holdout is not verified")
    raw, _, _, _, projector, dataset_path, geometry_path, _ = system_arrays("ieee118_acpf")
    if (manifest["source_hashes"]["dataset"] != sha(dataset_path) or
            manifest["source_hashes"]["geometry"] != sha(geometry_path)):
        raise ValueError("training dataset or geometry changed")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    fixed = raw["fixed_output_values"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    output.mkdir(parents=True)
    rows = []
    for seed in manifest["config"]["seeds"]:
        source_job, = (row for row in manifest["jobs"] if row["seed"] == seed)
        for mode in manifest["config"]["modes"]:
            folder = training / mode / str(seed)
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            if (metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["manifest_sha256"] != sha(manifest_path) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"low-label checkpoint differs from prelock: {mode}/{seed}")
            network = make_network("ieee118_acpf", mode, seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                               weights_only=False)["state_dict"], strict=True)
            network.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    network(torch.as_tensor(part, dtype=torch.float64)).cpu().numpy()
                    for part in np.array_split(x, max(1, math.ceil(len(x) / 256)))])
            state = np.empty((len(q), 181), dtype=np.float64)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
            state[:, removed] = fixed
            residual = np.asarray([
                np.linalg.norm(physical.residual(estimate, parameter)) /
                math.sqrt(physical.state_dimension)
                for estimate, parameter in zip(state, q)])
            vector_dir = output / mode / str(seed)
            vector_dir.mkdir(parents=True)
            vectors = vector_dir / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=state,
                                residual_per_sample=residual)
            rows.append({"mode": mode, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "training_wall_sec": metrics["training_wall_sec"],
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vectors)})
    summaries = {}
    for mode in manifest["config"]["modes"]:
        group = [row for row in rows if row["mode"] == mode]
        summaries[mode] = {"mse_mean": statistics.mean(r["standardized_mse"] for r in group),
                           "mse_sample_sd": statistics.stdev(r["standardized_mse"] for r in group),
                           "residual_mean": statistics.mean(r["physical_residual_mean"] for r in group),
                           "residual_sample_sd": statistics.stdev(r["physical_residual_mean"] for r in group),
                           "trainable_parameters": group[0]["trainable_parameters"],
                           "mean_training_wall_sec": statistics.mean(r["training_wall_sec"] for r in group)}
    paired = []
    for seed in manifest["config"]["seeds"]:
        cohort = {row["mode"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed,
                       "physics_minus_generic_mse": cohort["physics"]["standardized_mse"] - cohort["generic"]["standardized_mse"],
                       "physics_minus_original_mse": cohort["physics"]["standardized_mse"] - cohort["original"]["standardized_mse"],
                       "physics_minus_generic_residual": cohort["physics"]["physical_residual_mean"] - cohort["generic"]["physical_residual_mean"]})
    report = {"status": "E06_IEEE_LOWLABEL_HOLDOUT_EVALUATED_EXPLORATORY",
              "training_protocol": manifest["status"], "supervised_train_count": manifest["config"]["supervised_train_count"],
              "holdout_count": len(q), "rows": rows, "summaries": summaries,
              "paired": paired,
              "physics_mse_wins_vs_generic": sum(r["physics_minus_generic_mse"] < 0 for r in paired),
              "physics_mse_wins_vs_original": sum(r["physics_minus_original_mse"] < 0 for r in paired),
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "source_hashes": {"training_manifest": sha(manifest_path),
                                "holdout_manifest": sha(holdout_manifest_path),
                                "labels": sha(labels_path),
                                "label_quality": sha(quality_path),
                                "code": sha(Path(__file__))},
              "scope": manifest["config"]["scope"]}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.manifest.resolve(), args.training.resolve(), args.out.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "training_protocol", "summaries",
                       "physics_mse_wins_vs_generic")}, indent=2))


if __name__ == "__main__":
    main()
