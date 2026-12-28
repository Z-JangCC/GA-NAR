"""Independently replay both V10 operator variants on real IEEE holdout data."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_deeponet_h7 import sha
from rebuttal.run_e06_v10_deeponet import make_model
from rebuttal.run_e06_v10_discrete_deeponet import DiscreteDeepONet


VARIANTS = ("continuous", "discrete")


def verify(root: Path, output: Path, csv_path: Path) -> dict:
    config = json.loads((root / "configs/g1_physics_regularized_v10.json").read_text())
    dataset = root / config["dataset"]
    holdout = root / "rebuttal_runs/G1_REVISED_HOLDOUT_V10/labels.npz"
    reference_path = root / "audits/g1_holdout_v10_verification.json"
    reference = json.loads(reference_path.read_text())
    if (reference["status"] != "PASS_G1_IEEE_V10_NEW_HOLDOUT_MSE_RESIDUAL_REPLAYED_EXPLORATORY" or
            reference["paper_faithful_result"]):
        raise ValueError("V10 candidate audit changed")
    with np.load(dataset, allow_pickle=False) as data:
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(holdout, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
    x = (q - q_mean) / q_scale
    target = (z[:, retained] - z_mean) / z_scale
    physics = make_system("ieee118_acpf")
    results = []
    for variant in VARIANTS:
        name = ("E06_V10_IEEE_DISCRETE_DEEPONET_V1" if variant == "discrete" else
                "E06_V10_IEEE_DEEPONET_V1")
        manifest_name = ("e06_v10_discrete_deeponet_locked_v1.json" if variant == "discrete" else
                         "e06_v10_deeponet_locked_v1.json")
        manifest_path = root / "configs" / manifest_name
        manifest = json.loads(manifest_path.read_text())
        folder = root / "rebuttal_runs" / name
        evaluation = root / "rebuttal_runs" / (name + "_HOLDOUT_V2")
        summary = json.loads((evaluation / "summary.json").read_text())
        if (summary["status"] != "E06_V10_IEEE_DEEPONET_HOLDOUT_EVALUATED_EXPLORATORY" or
                summary["variant"] != variant or summary["jobs"] != 3 or
                summary["manifest_sha256"] != sha(manifest_path) or
                summary["holdout_labels_sha256"] != sha(holdout) or
                summary["candidate_reference_sha256"] != sha(reference_path) or
                summary["evaluation_code_sha256"] != sha(root / "rebuttal/evaluate_e06_v10_deeponet.py") or
                summary["holdout_used_for_selection"] or summary["paper_faithful_result"]):
            raise ValueError(f"Invalid V10 {variant} evaluation summary")
        for row in summary["rows"]:
            seed = row["seed"]
            run = folder / str(seed)
            checkpoint = run / "checkpoint.pt"
            metrics_path = run / "metrics.json"
            vectors = evaluation / str(seed) / "predictions_holdout.npz"
            if (row["checkpoint_sha256"] != sha(checkpoint) or
                    row["training_metrics_sha256"] != sha(metrics_path) or
                    row["prediction_vectors_sha256"] != sha(vectors)):
                raise ValueError(f"V10 {variant}/{seed} source changed")
            with np.load(vectors, allow_pickle=False) as saved:
                prediction = saved["prediction_std"]
                physical = saved["physical_prediction"]
                residual = saved["physical_residuals"]
            if (prediction.shape != target.shape or physical.shape != z.shape or
                    residual.shape != (len(q),) or not np.isfinite(prediction).all() or
                    not np.isfinite(residual).all()):
                raise ValueError(f"V10 {variant}/{seed} vectors invalid")
            mse = float(np.mean((prediction - target) ** 2))
            residual_mean = float(np.mean(residual))
            physical_error = float(np.max(np.abs(physical[:, retained] -
                                                 (prediction * z_scale + z_mean))))
            if (abs(mse - row["mse_std"]) > 1e-12 or
                    abs(residual_mean - row["physical_residual_mean"]) > 1e-12 or
                    physical_error > 1e-10):
                raise ValueError(f"V10 {variant}/{seed} MSE or physical transform differs")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if variant == "discrete":
                arch = manifest["architecture"]
                model = DiscreteDeepONet(arch["width"], arch["rank"])
            else:
                model = make_model(seed, manifest["architecture"])
            model.load_state_dict(payload["state_dict"], strict=True)
            model.double().eval()
            spots = (0, len(q) // 2, len(q) - 1)
            with torch.no_grad():
                replay = model(torch.as_tensor(x[list(spots)], dtype=torch.float64)).numpy()
            replay_error = float(np.max(np.abs(replay - prediction[list(spots)])))
            residual_error = max(abs(float(np.linalg.norm(physics.residual(physical[i], q[i])) /
                                               math.sqrt(physics.state_dimension)) - residual[i])
                                 for i in spots)
            if replay_error > 2e-8 or residual_error > 1e-10:
                raise ValueError(f"V10 {variant}/{seed} checkpoint or residual spot differs")
            results.append({"variant": variant, "seed": seed, "mse_std": mse,
                            "physical_residual_mean": residual_mean,
                            "trainable_parameters": manifest["architecture"]["trainable_parameters"],
                            "best_epoch": row["best_epoch"],
                            "training_wall_sec": row["training_wall_sec"],
                            "max_prediction_spot_error": replay_error,
                            "max_residual_spot_error": residual_error,
                            "checkpoint_sha256": sha(checkpoint),
                            "vectors_sha256": sha(vectors)})
    if len(results) != 6:
        raise ValueError("Both V10 operator matrices require all six runs")
    candidate = {row["seed"]: row for row in reference["rows"]
                 if row["cohort"] == "v10_rho_pi_physics"}
    summaries = {}
    for variant in VARIANTS:
        rows = [row for row in results if row["variant"] == variant]
        summaries[variant] = {
            "mse_mean": statistics.mean(row["mse_std"] for row in rows),
            "mse_sample_sd": statistics.stdev(row["mse_std"] for row in rows),
            "residual_mean": statistics.mean(row["physical_residual_mean"] for row in rows),
            "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in rows),
            "candidate_mse_wins": sum(candidate[row["seed"]]["mse_mean"] < row["mse_std"] for row in rows),
            "candidate_residual_wins": sum(candidate[row["seed"]]["physical_residual_mean"] <
                                           row["physical_residual_mean"] for row in rows),
        }
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("variant", "seed", "mse_std", "physical_residual_mean",
              "trainable_parameters", "best_epoch", "training_wall_sec")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: row[key] for key in fields} for row in results)
    report = {"status": "PASS_E06_V10_IEEE_TWO_DEEPONET_VARIANTS_HOLDOUT_REPLAYED",
              "jobs": len(results), "holdout_count": len(q),
              "candidate": reference["by_cohort"]["v10_rho_pi_physics"],
              "summaries": summaries, "rows": results,
              "paper_faithful_result": False, "geometry_gate_certified": False,
              "candidate_has_extra_rho_pi_targets": True,
              "holdout_used_for_training_or_selection": False,
              "original_test_re_evaluated": False,
              "max_prediction_spot_error": max(row["max_prediction_spot_error"] for row in results),
              "max_residual_spot_error": max(row["max_residual_spot_error"] for row in results),
              "source_hashes": {"dataset": sha(dataset), "holdout": sha(holdout),
                                "reference": sha(reference_path), "per_seed_csv": sha(csv_path)},
              "claim_boundary": "Both operator variants were locked from original-validation information before their independent holdout evaluation. The V10 candidate receives additional uncertified rho/pi targets; its geometry gate remains unresolved, so this is not a final submitted-method comparison."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root.resolve(), args.out.resolve(), args.csv.resolve())
    print(json.dumps({"status": report["status"],
                      "candidate": report["candidate"],
                      "summaries": report["summaries"]}, indent=2))


if __name__ == "__main__":
    main()
