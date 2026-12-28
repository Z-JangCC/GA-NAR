"""Independently recompute both metrics on the frozen real IEEE holdout."""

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
from rebuttal.evaluate_g1_holdout_v10 import COHORTS
from rebuttal.run_g1_physics_regularized_v10 import sha


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    evaluation_root = root / "rebuttal_runs/G1_PHYSICS_HOLDOUT_EVAL_V10"
    summary_path = evaluation_root / "summary.json"
    source = json.loads(summary_path.read_text())
    labels_path = root / "rebuttal_runs/G1_REVISED_HOLDOUT_V10/labels.npz"
    quality_path = root / "audits/g1_ieee_holdout_v10_quality.json"
    v9_path = root / "audits/g1_revised_supervision_v9_verification.json"
    v10_path = root / "audits/g1_physics_training_v10_verification.json"
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    target_path = root / "rebuttal_runs/E04J_IEEE_EXACT_TARGETS_V8/geometry_targets.npz"
    if (source["status"] != "G1_IEEE_V10_NEW_REAL_HOLDOUT_9_CHECKPOINTS_EVALUATED_EXPLORATORY" or
            source["jobs"] != 9 or source["holdout_count"] != 2000 or
            source["cohorts"] != [name for name, _ in COHORTS] or
            source["holdout_used_for_selection"] or
            source["original_test_re_evaluated"] or
            source["paper_faithful_result"] or source["geometry_gate_certified"] or
            source["source_hashes"]["holdout_quality"] != sha(quality_path) or
            source["source_hashes"]["holdout_labels"] != sha(labels_path) or
            source["source_hashes"]["v9_verification"] != sha(v9_path) or
            source["source_hashes"]["v10_training_verification"] != sha(v10_path) or
            source["source_hashes"]["dataset"] != sha(dataset_path) or
            source["source_hashes"]["geometry_targets"] != sha(target_path) or
            source["source_hashes"]["code"] != sha(root / "rebuttal/evaluate_g1_holdout_v10.py")):
        raise ValueError("V10 holdout evaluation is incomplete or stale")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
        z_mean, z_scale = dataset["z_mean"], dataset["z_scale"]
        retained, removed = (dataset[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = dataset["fixed_output_values"]
    with np.load(target_path, allow_pickle=False) as targets:
        projector = targets["projector"]
    x = ((q - q_mean) / q_scale).astype(np.float64)
    target_std = ((z[:, retained] - z_mean) / z_scale).astype(np.float64)
    system = make_system("ieee118_acpf")
    rows = []
    for cohort, relative in COHORTS:
        for seed in (0, 1, 2):
            row = next(item for item in source["rows"]
                       if item["cohort"] == cohort and item["seed"] == seed)
            checkpoint = root / relative / str(seed) / "checkpoint.pt"
            metrics_path = checkpoint.with_name("metrics.json")
            vectors_path = evaluation_root / cohort / str(seed) / "predictions_holdout.npz"
            if (row["checkpoint_sha256"] != sha(checkpoint) or
                    row["training_metrics_sha256"] != sha(metrics_path) or
                    row["prediction_vectors_sha256"] != sha(vectors_path)):
                raise ValueError("V10 holdout vector or checkpoint hash mismatch")
            with np.load(vectors_path, allow_pickle=False) as saved:
                if not np.array_equal(saved["q"], q):
                    raise ValueError("V10 holdout inputs differ between cohorts")
                prediction, full = saved["prediction_std"], saved["physical_prediction"]
                saved_residual = saved["physical_residuals"]
            if (prediction.shape != (2000, 180) or full.shape != (2000, 181) or
                    not np.allclose(full[:, retained], prediction * z_scale + z_mean,
                                    rtol=0, atol=1e-10) or
                    not np.allclose(full[:, removed], fixed, rtol=0, atol=1e-12)):
                raise ValueError("V10 holdout physical output reconstruction differs")
            mse = float(np.mean((prediction - target_std) ** 2))
            residuals = np.asarray([
                np.linalg.norm(system.residual(state, parameter)) /
                math.sqrt(system.state_dimension)
                for state, parameter in zip(full, q)])
            if (not np.allclose(residuals, saved_residual, rtol=0, atol=1e-10) or
                    not np.isclose(mse, row["holdout_mse_std"], rtol=0, atol=1e-10) or
                    not np.isclose(residuals.mean(), row["holdout_physical_residual_mean"],
                                   rtol=0, atol=1e-10)):
                raise ValueError("V10 holdout MSE or physical residual differs")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
            model.load_state_dict(payload["state_dict"])
            model = model.double().eval()
            with torch.no_grad():
                spot = model(torch.as_tensor(x[:1])).numpy()[0]
            spot_error = float(np.max(np.abs(spot - prediction[0])))
            if spot_error > 1e-10:
                raise ValueError("V10 holdout checkpoint does not replay saved prediction")
            rows.append({"cohort": cohort, "seed": seed,
                         "mse_mean": mse,
                         "physical_residual_mean": float(residuals.mean()),
                         "physical_residual_sample_sd": float(np.std(residuals, ddof=1)),
                         "checkpoint_spot_max_abs_error": spot_error,
                         "prediction_vectors_sha256": sha(vectors_path)})
    by_cohort = {}
    for cohort, _ in COHORTS:
        members = [row for row in rows if row["cohort"] == cohort]
        by_cohort[cohort] = {
            "mse_mean": statistics.mean(row["mse_mean"] for row in members),
            "mse_sample_sd": statistics.stdev(row["mse_mean"] for row in members),
            "residual_mean": statistics.mean(row["physical_residual_mean"] for row in members),
            "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in members),
        }
        for key in by_cohort[cohort]:
            if not np.isclose(by_cohort[cohort][key], source["by_cohort"][cohort][key],
                              rtol=0, atol=1e-10):
                raise ValueError("V10 cohort summary differs from independently replayed vectors")
    report = {"status": "PASS_G1_IEEE_V10_NEW_HOLDOUT_MSE_RESIDUAL_REPLAYED_EXPLORATORY",
              "jobs": len(rows), "holdout_count": 2000,
              "cohorts": [name for name, _ in COHORTS],
              "seeds": [0, 1, 2], "rows": rows,
              "by_cohort": by_cohort,
              "holdout_used_for_selection": False,
              "original_test_re_evaluated": False,
              "paper_faithful_result": False,
              "geometry_gate_certified": False,
              "source_hashes": {"evaluation_summary": sha(summary_path),
                                "holdout_labels": sha(labels_path),
                                "holdout_quality": sha(quality_path),
                                "v9_verification": sha(v9_path),
                                "v10_training_verification": sha(v10_path),
                                "code": sha(Path(__file__))},
              "scope": "Independent full-vector MSE and NumPy physical-residual replay plus checkpoint prediction spots for all nine frozen models on one split-disjoint real-solver holdout. Evidence remains revised-method exploratory, not Full GA-NAR or Appendix J certification."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({"status": report["status"], "jobs": report["jobs"],
                      "by_cohort": report["by_cohort"]}, indent=2))


if __name__ == "__main__":
    main()
