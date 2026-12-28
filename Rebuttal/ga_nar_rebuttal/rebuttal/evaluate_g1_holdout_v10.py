"""Evaluate frozen V9/V10 checkpoints once on the new real IEEE holdout."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_g1_physics_regularized_v10 import sha


COHORTS = (
    ("v9_no_aux", "rebuttal_runs/G1_REVISED_EXACT_TRACE_V9/revised_no_aux"),
    ("v9_rho_pi_aux", "rebuttal_runs/G1_REVISED_EXACT_TRACE_V9/revised_rho_pi_aux"),
    ("v10_rho_pi_physics", "rebuttal_runs/G1_PHYSICS_REGULARIZED_V10"),
)


def evaluate(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    quality_path = root / "audits/g1_ieee_holdout_v10_quality.json"
    v9_path = root / "audits/g1_revised_supervision_v9_verification.json"
    v10_path = root / "audits/g1_physics_training_v10_verification.json"
    target_path = root / "rebuttal_runs/E04J_IEEE_EXACT_TARGETS_V8/geometry_targets.npz"
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    quality = json.loads(quality_path.read_text())
    v9 = json.loads(v9_path.read_text())
    v10 = json.loads(v10_path.read_text())
    if (quality["status"] != "PASS_G1_IEEE_V10_INDEPENDENT_REAL_SOLVER_HOLDOUT_NOT_EVALUATED" or
            quality["model_evaluation_started"] or
            v9["status"] != "G1_REVISED_EXACT_TRACE_6_RUNS_MSE_RESIDUAL_VERIFIED_NOT_PAPER_CLAIM" or
            v10["status"] != "PASS_G1_IEEE_V10_PHYSICS_TRAINING_VALIDATION_ONLY" or
            v10["jobs"] != 3 or v10["independent_holdout_evaluated"] or
            v9["paper_faithful_result"] or v10["paper_faithful_result"]):
        raise ValueError("V10 model cohorts are not frozen before holdout evaluation")
    holdout_path = root / "rebuttal_runs/G1_REVISED_HOLDOUT_V10/labels.npz"
    if quality["source_hashes"]["labels"] != sha(holdout_path):
        raise ValueError("V10 real-solver holdout changed")
    with np.load(holdout_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
        z_mean, z_scale = dataset["z_mean"], dataset["z_scale"]
        retained, removed = (dataset[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = dataset["fixed_output_values"]
    with np.load(target_path, allow_pickle=False) as target:
        projector = target["projector"]
    x = ((q - q_mean) / q_scale).astype(np.float64)
    target_std = ((z[:, retained] - z_mean) / z_scale).astype(np.float64)
    expected = {}
    for row in v9["rows"]:
        key = ("v9_no_aux" if row["variant"] == "revised_no_aux" else "v9_rho_pi_aux",
               row["seed"])
        expected[key] = row
    for row in v10["rows"]:
        expected[("v10_rho_pi_physics", row["seed"])] = row
    if len(expected) != 9:
        raise ValueError("V10 holdout matrix has missing frozen checkpoints")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V10 holdout evaluation exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    system = make_system("ieee118_acpf")
    rows = []
    for cohort, relative in COHORTS:
        for seed in (0, 1, 2):
            folder = root / relative / str(seed)
            metrics_path, checkpoint = folder / "metrics.json", folder / "checkpoint.pt"
            binding = expected[(cohort, seed)]
            if (binding["metrics_sha256"] != sha(metrics_path) or
                    binding["checkpoint_sha256"] != sha(checkpoint)):
                raise ValueError("V10 frozen checkpoint differs from source audit")
            model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["state_dict"])
            model = model.double().eval()
            with torch.no_grad():
                prediction = model(torch.as_tensor(x)).numpy()
            full = np.empty((len(q), 181), dtype=float)
            full[:, retained] = prediction * z_scale + z_mean
            full[:, removed] = fixed
            residuals = np.asarray([
                np.linalg.norm(system.residual(state, parameter)) /
                math.sqrt(system.state_dimension)
                for state, parameter in zip(full, q)])
            if (not np.isfinite(prediction).all() or
                    not np.isfinite(residuals).all()):
                raise ValueError("V10 holdout prediction is nonfinite")
            mse = float(np.mean((prediction - target_std) ** 2))
            out_dir = output / cohort / str(seed)
            out_dir.mkdir(parents=True, exist_ok=True)
            vectors_path = out_dir / "predictions_holdout.npz"
            np.savez_compressed(vectors_path, q=q, prediction_std=prediction,
                                physical_prediction=full, physical_residuals=residuals)
            rows.append({"cohort": cohort, "seed": seed,
                         "holdout_mse_std": mse,
                         "holdout_physical_residual_mean": float(residuals.mean()),
                         "holdout_physical_residual_sample_sd": float(np.std(residuals, ddof=1)),
                         "checkpoint_sha256": sha(checkpoint),
                         "training_metrics_sha256": sha(metrics_path),
                         "prediction_vectors_sha256": sha(vectors_path)})
            print(f"V10 holdout evaluation {cohort}/{seed} complete", flush=True)
    summaries = {}
    for cohort, _ in COHORTS:
        members = [row for row in rows if row["cohort"] == cohort]
        summaries[cohort] = {
            "mse_mean": statistics.mean(row["holdout_mse_std"] for row in members),
            "mse_sample_sd": statistics.stdev(row["holdout_mse_std"] for row in members),
            "residual_mean": statistics.mean(row["holdout_physical_residual_mean"] for row in members),
            "residual_sample_sd": statistics.stdev(row["holdout_physical_residual_mean"] for row in members),
        }
    paired = []
    for seed in (0, 1, 2):
        cohort = {row["cohort"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed,
                       "physics_minus_aux_mse": (cohort["v10_rho_pi_physics"]["holdout_mse_std"] -
                                                 cohort["v9_rho_pi_aux"]["holdout_mse_std"]),
                       "physics_minus_aux_residual": (cohort["v10_rho_pi_physics"]["holdout_physical_residual_mean"] -
                                                      cohort["v9_rho_pi_aux"]["holdout_physical_residual_mean"]),
                       "physics_minus_no_aux_mse": (cohort["v10_rho_pi_physics"]["holdout_mse_std"] -
                                                    cohort["v9_no_aux"]["holdout_mse_std"]),
                       "physics_minus_no_aux_residual": (cohort["v10_rho_pi_physics"]["holdout_physical_residual_mean"] -
                                                         cohort["v9_no_aux"]["holdout_physical_residual_mean"])})
    report = {"status": "G1_IEEE_V10_NEW_REAL_HOLDOUT_9_CHECKPOINTS_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "cohorts": [name for name, _ in COHORTS],
              "seeds": [0, 1, 2], "jobs": len(rows),
              "rows": rows, "by_cohort": summaries,
              "paired_differences": paired,
              "holdout_used_for_selection": False,
              "original_test_re_evaluated": False,
              "paper_faithful_result": False,
              "geometry_gate_certified": False,
              "source_hashes": {"holdout_quality": sha(quality_path),
                                "holdout_labels": sha(holdout_path),
                                "v9_verification": sha(v9_path),
                                "v10_training_verification": sha(v10_path),
                                "dataset": sha(dataset_path),
                                "geometry_targets": sha(target_path),
                                "code": sha(Path(__file__))},
              "scope": "One prospective physical holdout evaluation of three frozen rank-5 cohorts and paired seeds. All rows report standardized MSE and independently computed physical residual; the original test set is not reread. The geometry targets remain uncertified."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.root, args.out)
    print(json.dumps({"status": report["status"], "jobs": report["jobs"],
                      "by_cohort": report["by_cohort"]}, indent=2))


if __name__ == "__main__":
    main()
