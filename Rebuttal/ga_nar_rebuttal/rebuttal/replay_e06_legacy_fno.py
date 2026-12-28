"""Strict CPU replay of archived Heat FNO, without cross-protocol ranking."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar.models.fno import FourierNeuralOperatorBaseline
from ganar.systems import make_system


PROTOCOL = "HISTORICAL_GANAR_OPTIMIZED_FINAL_V1_FNO"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def replay(workspace: Path, main_release: Path, output: Path) -> dict:
    workspace, main_release, output = workspace.resolve(), main_release.resolve(), output.resolve()
    dataset = workspace / "data_store/processed/nonlinear_heat_fem/dataset.npz"
    main_dataset = main_release / "data_store/processed/nonlinear_heat_fem/dataset.npz"
    if sha(dataset) != sha(main_dataset):
        raise ValueError("historical FNO and legacy main Heat datasets differ")
    with np.load(dataset, allow_pickle=False) as data:
        test = data["test"].astype(int)
        q = data["q"][test]
        z = data["z"][test]
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
    x = (q - q_mean) / q_scale
    target = (z - z_mean) / z_scale
    torch.set_num_threads(1)
    system = make_system("nonlinear_heat_fem")
    source_code = workspace / "ganar/models/fno.py"
    physical_code = workspace / "ganar/systems/nonlinear_heat.py"
    rows = []
    for seed in (0, 1, 2):
        source = workspace / "outputs/nonlinear_heat_fem/fno" / str(seed)
        metrics_path, checkpoint = source / "metrics.json", source / "checkpoint.pt"
        historical = json.loads(metrics_path.read_text())
        if (historical["system"] != "nonlinear_heat_fem" or historical["model"] != "fno" or
                historical["seed"] != seed or historical["protocol"] != "ganar-optimized-final-v1" or
                historical["status"] != "completed" or
                historical["train"]["epochs_completed"] != 400):
            raise ValueError(f"historical FNO metadata is inconsistent: {source}")
        model = FourierNeuralOperatorBaseline(x.shape[1], target.shape[1],
                                              q_mean=q_mean, q_scale=q_scale).double().eval()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if (saved["system"], saved["model"], saved["seed"]) != (
                "nonlinear_heat_fem", "fno", seed):
            raise ValueError(f"historical FNO checkpoint metadata differs: {checkpoint}")
        model.load_state_dict(saved["state_dict"], strict=True)
        if model.real_scalar_parameter_count != historical["fno_parameter_count"]:
            raise ValueError("FNO real parameter count changed")
        prediction_parts = []
        with torch.no_grad():
            for start in range(0, len(x), 32):
                batch = torch.as_tensor(x[start:start + 32], dtype=torch.float64)
                prediction_parts.append(model(batch).cpu().numpy())
        prediction = np.concatenate(prediction_parts)
        if prediction.shape != target.shape or not np.isfinite(prediction).all():
            raise ValueError("FNO replay output is not finite or has wrong dimension")
        mse = float(np.mean((prediction - target)**2))
        physical_prediction = prediction * z_scale + z_mean
        residual = np.asarray([system.residual(state, parameter)
                               for state, parameter in zip(physical_prediction, q)])
        residual_norm = np.linalg.norm(residual, axis=1) / np.sqrt(system.state_dimension)
        residual_mean = float(np.mean(residual_norm))
        if (not np.isclose(mse, historical["mse_std"], rtol=1e-7, atol=1e-12) or
                not np.isclose(residual_mean, historical["mean_physical_residual"],
                               rtol=1e-7, atol=1e-12)):
            raise ValueError(f"FNO checkpoint replay metric mismatch: seed {seed}")
        run = output / "E06_LEGACY_FNO_DIAGNOSTIC/nonlinear_heat_fem/reference/fno" / str(seed)
        run.mkdir(parents=True, exist_ok=True)
        vectors_path = run / "predictions_test.npz"
        np.savez_compressed(vectors_path, test_index=test, prediction_std=prediction,
                            residual_raw=residual)
        row = {"experiment_id": "E06_LEGACY_FNO_DIAGNOSTIC", "protocol_id": PROTOCOL,
               "system": "nonlinear_heat_fem", "activation": "reference",
               "variant": "fno", "seed": seed,
               "dataset_sha256": sha(dataset), "source_metrics_sha256": sha(metrics_path),
               "checkpoint_sha256": sha(checkpoint),
               "prediction_sha256": array_sha(prediction),
               "residual_sha256": array_sha(residual),
               "replayed_mse_std": mse,
               "historical_mse_std": historical["mse_std"],
               "replayed_residual_norm_mean": residual_mean,
               "historical_residual_norm_mean": historical["mean_physical_residual"],
               "real_parameter_count": model.real_scalar_parameter_count,
               "training_wall_sec_historical": historical["train"]["wall_time"],
               "epochs_historical": historical["train"]["epochs_completed"],
               "train_order_namespace": historical["train"].get("order_namespace"),
               "input_representation": "analytic Heat source field plus Cartesian grid coordinates",
               "additional_physics_calls_at_inference": 0,
               "comparison_status": "NOT_SAME_PROTOCOL_AS_LEGACY_MAIN_OR_PAPER_FAITHFUL",
               "status": "REPLAYED_CHECKPOINT_NOT_FAIR_E06_COMPARISON"}
        (run / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
        (run / "artifact_manifest.json").write_text(json.dumps({
            "dataset_sha256": row["dataset_sha256"],
            "source_metrics_sha256": row["source_metrics_sha256"],
            "checkpoint_sha256": row["checkpoint_sha256"],
            "fno_code_sha256": sha(source_code),
            "physical_code_sha256": sha(physical_code),
            "replay_code_sha256": sha(Path(__file__)),
            "vectors_sha256": sha(vectors_path),
            "prediction_sha256": row["prediction_sha256"],
            "residual_sha256": row["residual_sha256"],
        }, indent=2) + "\n")
        rows.append(row)
        print(f"FNO seed {seed}: MSE {mse:.9g}; residual {residual_mean:.9g}", flush=True)
    summary_path = output / "E06_LEGACY_FNO_DIAGNOSTIC/replayed_fno.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "THREE_HISTORICAL_FNO_CHECKPOINTS_REPLAYED_NOT_FAIR_E06",
              "runs": len(rows), "dataset_sha256": sha(dataset),
              "main_legacy_dataset_sha256": sha(main_dataset),
              "replay_summary_sha256": sha(summary_path),
              "fno_code_sha256": sha(source_code),
              "physical_code_sha256": sha(physical_code),
              "source_protocol": "ganar-optimized-final-v1",
              "main_protocol": "LEGACY_MAIN_RIDGE",
              "input_representation": rows[0]["input_representation"],
              "real_parameter_count": rows[0]["real_parameter_count"],
              "same_protocol_comparison": False,
              "scientific_performance_claim": False,
              "source_rows": [str(output / "E06_LEGACY_FNO_DIAGNOSTIC/nonlinear_heat_fem/reference/fno" /
                                  str(seed) / "metrics.json") for seed in (0, 1, 2)]}
    report_path = output / "E06_LEGACY_FNO_DIAGNOSTIC/status.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--main-release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = replay(args.workspace, args.main_release, args.out)
    print(json.dumps({key: report[key] for key in (
        "status", "runs", "dataset_sha256", "same_protocol_comparison",
        "real_parameter_count")}, indent=2))


if __name__ == "__main__":
    main()
