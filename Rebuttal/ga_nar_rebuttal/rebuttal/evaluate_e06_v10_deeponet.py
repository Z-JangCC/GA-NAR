"""Evaluate frozen E06 DeepONet models on the independent real IEEE holdout."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_deeponet_h7 import sha
from rebuttal.run_e06_v10_deeponet import STATUS, make_model
from rebuttal.run_e06_v10_discrete_deeponet import (
    STATUS as DISCRETE_STATUS, DiscreteDeepONet)


def evaluate(root: Path, manifest_path: Path, training: Path, output: Path,
             variant: str) -> dict:
    root, manifest_path, training, output = (path.resolve() for path in
                                             (root, manifest_path, training, output))
    manifest = json.loads(manifest_path.read_text())
    discrete = variant == "discrete"
    runner = ("run_e06_v10_discrete_deeponet.py" if discrete else
              "run_e06_v10_deeponet.py")
    expected_status = ("LOCKED_E06_V10_DISCRETE_DEEPONET_VALIDATION_FOLLOWUP" if discrete else
                       "LOCKED_E06_V10_IEEE_EXPLORATORY_NOT_FINAL_GANAR")
    if (manifest["status"] != expected_status or
            manifest["code_sha256"] != sha(root / "rebuttal" / runner) or
            manifest["seeds"] != [0, 1, 2]):
        raise ValueError("E06 V10 training manifest changed")
    config = json.loads((root / "configs/g1_physics_regularized_v10.json").read_text())
    dataset_path = root / config["dataset"]
    labels_path = root / "rebuttal_runs/G1_REVISED_HOLDOUT_V10/labels.npz"
    quality_path = root / config["independent_holdout_quality"]
    reference_path = root / "audits/g1_holdout_v10_verification.json"
    for key, path in (("dataset", dataset_path), ("holdout_labels", labels_path),
                      ("holdout_quality", quality_path),
                      ("v10_reference_audit", reference_path)):
        if manifest["source_hashes"][key] != sha(path):
            raise ValueError(f"E06 V10 source changed: {path}")
    reference = json.loads(reference_path.read_text())
    if (reference["status"] != "PASS_G1_IEEE_V10_NEW_HOLDOUT_MSE_RESIDUAL_REPLAYED_EXPLORATORY" or
            reference["paper_faithful_result"] or reference["holdout_used_for_selection"]):
        raise ValueError("V10 candidate reference is not valid")
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
        q_val, z_val = data["q"][data["val"].astype(int)], data["z"][data["val"].astype(int)]
    with np.load(labels_path, allow_pickle=False) as holdout:
        q, z = holdout["q"], holdout["z"]
    if q.shape != (2000, 99) or z.shape != (2000, 181):
        raise ValueError("Unexpected independent IEEE holdout shape")
    x = (q - q_mean) / q_scale
    target = (z[:, retained] - z_mean) / z_scale
    x_val = (q_val - q_mean) / q_scale
    y_val = (z_val - z_mean) / z_scale
    physics = make_system("ieee118_acpf")
    if output.exists():
        raise FileExistsError(output)
    rows = []
    for seed in manifest["seeds"]:
        run_dir = training / str(seed)
        metrics_path, checkpoint = run_dir / "metrics.json", run_dir / "checkpoint.pt"
        metrics = json.loads(metrics_path.read_text())
        if (metrics["status"] != (DISCRETE_STATUS if discrete else STATUS) or
                metrics["seed"] != seed or
                metrics["manifest_sha256"] != sha(manifest_path) or
                metrics["checkpoint_sha256"] != sha(checkpoint) or
                metrics["independent_holdout_evaluated"] or
                metrics["original_test_evaluated"] or metrics["test_used_for_selection"]):
            raise ValueError(f"E06 V10 checkpoint not valid: seed {seed}")
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if discrete:
            architecture = manifest["architecture"]
            model = DiscreteDeepONet(architecture["width"], architecture["rank"])
        else:
            model = make_model(seed, manifest["architecture"])
        model.load_state_dict(payload["state_dict"], strict=True)
        model.double().eval()
        with torch.no_grad():
            val_prediction = np.concatenate([
                model(torch.as_tensor(chunk, dtype=torch.float64)).numpy()
                for chunk in np.array_split(x_val, math.ceil(len(x_val) / 256))])
            prediction = np.concatenate([
                model(torch.as_tensor(chunk, dtype=torch.float64)).numpy()
                for chunk in np.array_split(x, math.ceil(len(x) / 256))])
        val_mse = float(np.mean((val_prediction - y_val) ** 2))
        validation_replay_error = abs(val_mse - metrics["best_validation_mse"])
        if validation_replay_error > 2e-8:
            raise ValueError(f"E06 V10 validation checkpoint does not replay: seed {seed}")
        full = np.empty((len(q), 181), dtype=np.float64)
        full[:, retained] = prediction * z_scale + z_mean
        full[:, removed] = fixed
        residual = np.asarray([
            np.linalg.norm(physics.residual(state, parameter)) /
            math.sqrt(physics.state_dimension)
            for state, parameter in zip(full, q)])
        if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
            raise ValueError(f"E06 V10 nonfinite holdout: seed {seed}")
        folder = output / str(seed)
        folder.mkdir(parents=True)
        vectors_path = folder / "predictions_holdout.npz"
        np.savez_compressed(vectors_path, prediction_std=prediction,
                            physical_prediction=full, physical_residuals=residual)
        rows.append({"seed": seed, "mse_std": float(np.mean((prediction - target) ** 2)),
                     "physical_residual_mean": float(residual.mean()),
                     "physical_residual_sample_sd": float(np.std(residual, ddof=1)),
                     "validation_mse_replayed": val_mse,
                     "validation_replay_abs_error": validation_replay_error,
                     "best_epoch": metrics["best_epoch"],
                     "training_wall_sec": metrics["training_wall_sec"],
                     "checkpoint_sha256": sha(checkpoint),
                     "training_metrics_sha256": sha(metrics_path),
                     "prediction_vectors_sha256": sha(vectors_path)})
        print(f"E06 V10 DeepONet holdout seed {seed} evaluated", flush=True)
    candidate = {row["seed"]: row for row in reference["rows"]
                 if row["cohort"] == "v10_rho_pi_physics"}
    if set(candidate) != {0, 1, 2}:
        raise ValueError("V10 candidate seeds are incomplete")
    paired = [{"seed": row["seed"],
               "candidate_minus_deeponet_mse": candidate[row["seed"]]["mse_mean"] - row["mse_std"],
               "candidate_minus_deeponet_residual": (
                   candidate[row["seed"]]["physical_residual_mean"] - row["physical_residual_mean"])}
              for row in rows]
    report = {"status": "E06_V10_IEEE_DEEPONET_HOLDOUT_EVALUATED_EXPLORATORY",
              "variant": variant,
              "jobs": 3, "holdout_count": len(q), "seeds": manifest["seeds"],
              "operator_mse_mean": statistics.mean(row["mse_std"] for row in rows),
              "operator_mse_sample_sd": statistics.stdev(row["mse_std"] for row in rows),
              "operator_residual_mean": statistics.mean(row["physical_residual_mean"] for row in rows),
              "operator_residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in rows),
              "candidate_mse_wins": sum(row["candidate_minus_deeponet_mse"] < 0 for row in paired),
              "candidate_residual_wins": sum(row["candidate_minus_deeponet_residual"] < 0 for row in paired),
              "paired": paired, "rows": rows,
              "geometry_gate_certified": False, "paper_faithful_result": False,
              "holdout_used_for_selection": False, "original_test_re_evaluated": False,
              "manifest_sha256": sha(manifest_path),
              "evaluation_code_sha256": sha(Path(__file__)),
              "holdout_labels_sha256": sha(labels_path),
              "candidate_reference_sha256": sha(reference_path),
              "claim_boundary": "Revised rank-5 IEEE layer-wise candidate versus capacity-matched DeepONet on the same independent real-solver holdout. Candidate alone uses train-only rho/pi targets; the geometry gate remains uncertified. This is not a final submitted-method ranking."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variant", choices=("continuous", "discrete"), required=True)
    args = parser.parse_args()
    report = evaluate(args.root, args.manifest, args.training, args.out, args.variant)
    print(json.dumps({key: report[key] for key in
                      ("status", "operator_mse_mean", "operator_residual_mean",
                       "candidate_mse_wins", "candidate_residual_wins")}, indent=2))


if __name__ == "__main__":
    main()
