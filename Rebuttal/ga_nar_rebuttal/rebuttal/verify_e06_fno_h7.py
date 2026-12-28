"""Replay paired Heat FNO checkpoints and extend the E06 evidence table."""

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
from ganar_lw_independent.data import load_independent_dataset
from .run_e06_deeponet_h7 import sha
from .run_e06_fno_h7 import PairedHeatFNO, real_trainable_parameters


def verify(manifest_path: Path, runs: Path, workspace: Path,
           out: Path, csv_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    runner = Path(__file__).with_name("run_e06_fno_h7.py")
    fno_code = workspace.parents[1] / "ganar/models/fno.py"
    if (manifest["code_sha256"] != sha(runner) or
            manifest["fno_code_sha256"] != sha(fno_code) or
            manifest["seeds"] != [0, 1, 2] or len(manifest["jobs"]) != 3):
        raise ValueError("FNO manifest or source code changed")
    source = Path(manifest["source_root"])
    dataset = source / "data_store/processed/nonlinear_heat_fem/dataset.npz"
    data = load_independent_dataset("nonlinear_heat_fem", source)
    with np.load(dataset, allow_pickle=False) as raw:
        q_mean, q_scale = raw["q_mean"], raw["q_scale"]
        z_mean, z_scale = raw["z_mean"], raw["z_scale"]
        q_test = raw["q"][data.test]
    physics = make_system("nonlinear_heat_fem")
    rows = []
    for job in manifest["jobs"]:
        seed = job["seed"]
        run_dir = runs / "nonlinear_heat_fem/fno" / str(seed)
        metrics_path = run_dir / "metrics.json"
        checkpoint = run_dir / "checkpoint.pt"
        vectors = run_dir / "predictions_test.npz"
        warm = source / "ganar_lw_independent/results/nonlinear_heat_fem/pm_softplus" / str(seed) / "checkpoint.pt"
        metrics = json.loads(metrics_path.read_text())
        if (metrics["status"] != "EXPLORATORY_H7_HEAT_FNO_LEGACY_COMPARISON" or
                metrics["seed"] != seed or metrics["paper_faithful_result"] or
                metrics["test_used_for_selection"] or
                metrics["cublas_workspace_config"] != ":4096:8" or
                any(metrics[key] != sha(path) for key, path in
                    (("dataset_sha256", dataset), ("warm_checkpoint_sha256", warm),
                     ("checkpoint_sha256", checkpoint), ("vectors_sha256", vectors))) or
                metrics["manifest_sha256"] != sha(manifest_path)):
            raise ValueError(f"FNO artifacts or metadata invalid: seed {seed}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        warm_state = torch.load(warm, map_location="cpu", weights_only=False)["state_dict"]
        if not all(torch.equal(state["anchor." + key], value.to(state["anchor." + key].dtype))
                   for key, value in warm_state.items()):
            raise ValueError(f"FNO paired anchor changed: seed {seed}")
        model = PairedHeatFNO(data.x.shape[1], data.y.shape[1],
                              q_mean, q_scale, job["width"])
        model.load_state_dict(state, strict=True)
        if real_trainable_parameters(model) != job["real_trainable_parameters"]:
            raise ValueError(f"FNO trainable capacity changed: seed {seed}")
        model.double().eval()
        with torch.no_grad():
            replay = np.concatenate([
                model(torch.as_tensor(data.x[chunk], dtype=torch.float64)).numpy()
                for chunk in np.array_split(data.test, math.ceil(len(data.test) / 256))])
        with np.load(vectors, allow_pickle=False) as saved:
            indices = saved["test_index"]
            prediction = saved["prediction_std"]
            physical = saved["physical_prediction"]
            residual = saved["residual_per_sample"]
        if (not np.array_equal(indices, data.test) or
                prediction.shape != data.y[data.test].shape or
                not np.isfinite(prediction).all() or not np.isfinite(residual).all()):
            raise ValueError(f"FNO test vectors invalid: seed {seed}")
        replay_error = float(np.max(np.abs(prediction - replay)))
        physical_error = float(np.max(np.abs(physical - prediction * z_scale - z_mean)))
        residual_error = max(abs(float(np.linalg.norm(physics.residual(physical[i], q_test[i])) /
                                       math.sqrt(physics.state_dimension)) - residual[i])
                             for i in (0, len(indices) // 2, len(indices) - 1))
        mse = float(np.mean((prediction - data.y[data.test]) ** 2))
        residual_mean = float(np.mean(residual))
        if (replay_error > 2e-8 or physical_error > 1e-10 or residual_error > 1e-10 or
                abs(mse - metrics["mse_std"]) > 1e-12 or
                abs(residual_mean - metrics["residual_mean"]) > 1e-12):
            raise ValueError(f"FNO replay failed: seed {seed}")
        rows.append({"system": "nonlinear_heat_fem", "activation": "softplus",
                     "method": "fno", "seed": seed, "mse_std": mse,
                     "residual_mean": residual_mean,
                     "trainable_parameters": job["real_trainable_parameters"],
                     "training_wall_sec": metrics["training_wall_sec"],
                     "metrics_sha256": sha(metrics_path), "checkpoint_sha256": sha(checkpoint),
                     "max_prediction_replay_error": replay_error,
                     "max_residual_spot_error": residual_error})
    old_csv = workspace / "outputs/result_tables/e06_deeponet_h7_per_seed_v2.csv"
    old_audit = workspace / "audits/e06_deeponet_h7_verification_v2.json"
    audit = json.loads(old_audit.read_text())
    if audit["status"] != "PASS_9_DEEPONET_REPLAYS_45_PAIRED_H7_ROWS":
        raise ValueError("The preceding E06 comparison is not verified")
    with old_csv.open(newline="") as stream:
        prior = list(csv.DictReader(stream))
    if len(prior) != 45 or audit["per_seed_csv_sha256"] != sha(old_csv):
        raise ValueError("The preceding per-seed table changed")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("system", "activation", "method", "seed", "mse_std", "residual_mean",
               "trainable_parameters", "training_wall_sec", "metrics_sha256", "checkpoint_sha256")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: item[key] for key in columns} for item in prior + rows)
    legacy = {int(item["seed"]): item for item in prior
              if item["system"] == "nonlinear_heat_fem" and item["method"] == "legacy_ganar"}
    report = {"status": "PASS_3_HEAT_FNO_REPLAYS_48_E06_ROWS",
              "fno_jobs": 3, "comparison_rows": 48,
              "same_h7_split_and_paired_pm_anchor": True,
              "input_transform": manifest["input_representation"],
              "paper_faithful_result": False, "geometry_gate_certified": False,
              "test_used_for_selection": False,
              "max_parameter_gap_fraction": max(item["relative_parameter_gap"] for item in manifest["jobs"]),
              "max_prediction_replay_error": max(item["max_prediction_replay_error"] for item in rows),
              "max_residual_spot_error": max(item["max_residual_spot_error"] for item in rows),
              "mse_mean": statistics.mean(item["mse_std"] for item in rows),
              "mse_sample_sd": statistics.stdev(item["mse_std"] for item in rows),
              "residual_mean": statistics.mean(item["residual_mean"] for item in rows),
              "residual_sample_sd": statistics.stdev(item["residual_mean"] for item in rows),
              "legacy_mse_wins": sum(float(legacy[item["seed"]]["mse_std"]) < item["mse_std"] for item in rows),
              "legacy_residual_wins": sum(float(legacy[item["seed"]]["residual_mean"]) < item["residual_mean"] for item in rows),
              "manifest_sha256": sha(manifest_path), "prior_audit_sha256": sha(old_audit),
              "per_seed_csv_sha256": sha(csv_path), "rows": rows,
              "claim_boundary": "Exploratory H7 legacy Heat FNO with analytic source transform. Does not establish the submitted layer-wise GA-NAR or a SOTA ranking."}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.manifest, args.runs, args.workspace, args.out, args.csv)
    print(json.dumps({key: result[key] for key in
                      ("status", "fno_jobs", "comparison_rows", "mse_mean",
                       "residual_mean", "legacy_mse_wins", "legacy_residual_wins")}, indent=2))


if __name__ == "__main__":
    main()
