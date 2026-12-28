"""Frozen-checkpoint pi intervention for LrKz Q4; exploratory only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR


SETTINGS = (("ieee118_acpf", "relu"), ("kuramoto64", "relu"),
            ("nonlinear_heat_fem", "softplus"))
SEEDS = (0, 1, 2)
SOURCE_COHORT = "E03_LOCKED_DEVELOPMENT/E03_LOCKED_DEVELOPMENT"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_data(root: Path, system: str) -> tuple[dict, Path, Path]:
    workspace = root.parents[1]
    if system == "ieee118_acpf":
        dataset = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
        geometry = root / "data_store/geometry/ieee118_acpf_v2/geometry.json"
    else:
        base = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store"
        dataset = base / "processed" / system / "dataset.npz"
        geometry = base / "geometry" / system / "geometry.json"
    with np.load(dataset, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    return data, dataset, geometry


def physical_residual(system_name: str, data: dict, ids: np.ndarray,
                      prediction_std: np.ndarray) -> np.ndarray:
    physical = prediction_std * data["z_scale"] + data["z_mean"]
    if system_name == "ieee118_acpf":
        full = np.empty((len(ids), int(data["original_output_dimension"])))
        full[:, data["retained_output_indices"].astype(int)] = physical
        full[:, data["removed_output_indices"].astype(int)] = data["fixed_output_values"]
        physical = full
    system = make_system(system_name)
    return np.asarray([
        np.linalg.norm(system.residual(state, parameter)) / math.sqrt(system.state_dimension)
        for state, parameter in zip(physical, data["q"][ids])
    ])


def audit(root: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("intervention output exists; inspect it before rerun")
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    development_path = root / "configs/development_hyperparameters.json"
    development = json.loads(development_path.read_text())
    if development["test_used_for_selection"] or development["status"] != "LOCKED_DEVELOPMENT_HYPERPARAMETERS_VALIDATION_ONLY":
        raise ValueError("development scale was not locked from validation")
    scales = {row["system"]: row["selected"]["adapter_scale"] for row in development["systems"]}
    scales["kuramoto64"] = .1
    rows = []
    for system, activation in SETTINGS:
        data, dataset_path, geometry_path = load_data(root, system)
        test = data["test"].astype(int)
        x = ((data["q"][test] - data["q_mean"]) / data["q_scale"]).astype(np.float32)
        y = ((data["z"][test] - data["z_mean"]) / data["z_scale"]).astype(np.float32)
        projector = np.asarray(json.loads(geometry_path.read_text())["projector"], dtype=float)
        for seed in SEEDS:
            source = root / "rebuttal_runs" / SOURCE_COHORT / system / activation / "physics_true" / str(seed)
            metrics_path, checkpoint_path, saved_path = (source / name for name in
                                                         ("metrics.json", "checkpoint.pt", "predictions_test.npz"))
            metrics = json.loads(metrics_path.read_text())
            if (metrics["system"] != system or metrics["activation"] != activation or
                    metrics["variant"] != "physics_true" or metrics["seed"] != seed or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["geometry_sha256"] != sha(geometry_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                    metrics["vectors_sha256"] != sha(saved_path) or
                    metrics["test_used_for_selection"] or metrics["scientific_performance_result"]):
                raise ValueError(f"source checkpoint is not bound to its assets: {source}")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = PaperFaithfulGANR(x.shape[1], y.shape[1], projector, activation,
                                      adapter_scale=scales[system])
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            natural, uniform, learned_pi = [], [], []
            with torch.no_grad():
                for start in range(0, len(test), 256):
                    batch = torch.from_numpy(x[start:start + 256]).double()
                    original, aux = model(batch, return_aux=True)
                    fixed_pi = torch.full((len(batch), 2), .5, dtype=batch.dtype)
                    intervened = model(batch, controls={"pi": fixed_pi})
                    natural.append(original.numpy())
                    uniform.append(intervened.numpy())
                    learned_pi.append(aux["pi"].numpy())
            natural = np.concatenate(natural)
            uniform = np.concatenate(uniform)
            learned_pi = np.concatenate(learned_pi)
            with np.load(saved_path, allow_pickle=False) as saved:
                if not np.array_equal(saved["test_index"], test):
                    raise ValueError("test IDs changed")
                max_replay_diff = float(np.max(np.abs(natural - saved["prediction_std"])))
            if not np.isclose(max_replay_diff, 0, atol=1e-10):
                raise ValueError(f"checkpoint predictions do not replay: {system}/{seed}")
            natural_residual = physical_residual(system, data, test, natural)
            uniform_residual = physical_residual(system, data, test, uniform)
            natural_mse = float(np.mean((natural - y) ** 2))
            uniform_mse = float(np.mean((uniform - y) ** 2))
            if not np.isclose(natural_mse, metrics["standardized_test_mse"], atol=1e-10, rtol=0):
                raise ValueError("natural checkpoint MSE changed")
            destination = output / system / activation / str(seed)
            destination.mkdir(parents=True)
            vectors = destination / "intervention_test.npz"
            np.savez_compressed(vectors, test_index=test, natural_prediction_std=natural,
                                uniform_pi_prediction_std=uniform, learned_pi=learned_pi,
                                natural_residual=natural_residual, uniform_pi_residual=uniform_residual)
            rows.append({"system": system, "activation": activation, "seed": seed,
                         "test_count": len(test), "natural_mse": natural_mse,
                         "uniform_pi_mse": uniform_mse,
                         "uniform_minus_natural_mse": uniform_mse - natural_mse,
                         "natural_residual": float(natural_residual.mean()),
                         "uniform_pi_residual": float(uniform_residual.mean()),
                         "uniform_minus_natural_residual": float(uniform_residual.mean() - natural_residual.mean()),
                         "learned_pi_dominant_mean": float(learned_pi[:, 0].mean()),
                         "max_abs_natural_replay_diff": max_replay_diff,
                         "source_metrics_sha256": sha(metrics_path),
                         "source_checkpoint_sha256": sha(checkpoint_path),
                         "intervention_vectors_sha256": sha(vectors)})
    summary = []
    for system, activation in SETTINGS:
        group = [row for row in rows if row["system"] == system]
        summary.append({"system": system, "activation": activation, "seeds": 3,
                        "mean_uniform_minus_natural_mse": statistics.mean(
                            row["uniform_minus_natural_mse"] for row in group),
                        "uniform_pi_mse_worsens_seed_count": sum(
                            row["uniform_minus_natural_mse"] > 0 for row in group),
                        "mean_uniform_minus_natural_residual": statistics.mean(
                            row["uniform_minus_natural_residual"] for row in group),
                        "uniform_pi_residual_worsens_seed_count": sum(
                            row["uniform_minus_natural_residual"] > 0 for row in group)})
    report = {"status": "LRKZ_Q4_FROZEN_PI_INTERVENTION_EXPLORATORY_NOT_TRAINED_CONTROL",
              "cohort": SOURCE_COHORT, "jobs": len(rows), "systems": len(SETTINGS),
              "intervention": "Only pi is set to (0.5,0.5) during inference; rho, beta, weights and projector are unchanged.",
              "test_used_for_selection": False, "appendix_j_certified": False,
              "paper_faithful_result": False, "trained_uniform_pi_comparator": False,
              "rows": rows, "summary": summary,
              "source_hashes": {"model_code": sha(root / "rebuttal/model.py"),
                                "development_lock": sha(development_path),
                                "audit_code": sha(Path(__file__))},
              "scope": "Tests sensitivity of frozen gate-failed candidate checkpoints to pi. This is a test-set intervention diagnostic, not a retrained uniform-allocation attribution experiment."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
