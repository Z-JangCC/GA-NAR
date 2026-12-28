"""Verify trained pi-uniform controls and paired physics-true outcomes."""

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
from rebuttal.run_lrkz_q4_trained_pi_uniform import UniformPiGANR


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_data(root: Path, system: str) -> tuple[dict, Path]:
    dataset = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
               if system == "ieee118_acpf" else
               root.parents[1] / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" /
               system / "dataset.npz")
    with np.load(dataset, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}, dataset


def residual_mean(system: str, data: dict, test: np.ndarray,
                  prediction: np.ndarray) -> float:
    physical = prediction * data["z_scale"] + data["z_mean"]
    if system == "ieee118_acpf":
        full = np.empty((len(test), int(data["original_output_dimension"])))
        full[:, data["retained_output_indices"].astype(int)] = physical
        full[:, data["removed_output_indices"].astype(int)] = data["fixed_output_values"]
        physical = full
    impl = make_system(system)
    return float(np.mean([
        np.linalg.norm(impl.residual(state, parameter)) / math.sqrt(impl.state_dimension)
        for state, parameter in zip(physical, data["q"][test])]))


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_q4_trained_pi_uniform_v1.json"
    launch_path = root / "rebuttal_runs/LRKZ_Q4_TRAINED_PI_UNIFORM_V1/launch_summary.json"
    old_path = root / "audits/e03_mse_residual_verification.json"
    config, launch, old = (json.loads(path.read_text()) for path in
                           (config_path, launch_path, old_path))
    if (launch["jobs_expected"] != 9 or launch["jobs_passed"] != 9 or
            launch["config_sha256"] != sha(config_path) or
            old["status"] != "E03_TWO_EXPLORATORY_MATRICES_MSE_AND_RESIDUAL_VERIFIED" or
            old["jobs"] != 54):
        raise ValueError("source matrix is incomplete")
    old_rows = {(row["system"], row["activation"], row["seed"]): row
                for row in old["rows"] if row["cohort"] == "development_locked" and
                row["variant"] == "physics_true"}
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for system, activation in config["settings"]:
        data, dataset_path = load_data(root, system)
        test = data["test"].astype(int)
        target = ((data["z"][test] - data["z_mean"]) / data["z_scale"]).astype(np.float32)
        x = ((data["q"][test[:32]] - data["q_mean"]) / data["q_scale"]).astype(np.float32)
        geometry_path = (root / "data_store/geometry/ieee118_acpf_v2/geometry.json"
                         if system == "ieee118_acpf" else
                         root.parents[1] / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry" /
                         system / "geometry.json")
        projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
        for seed in config["seeds"]:
            folder = root / "rebuttal_runs/LRKZ_Q4_TRAINED_PI_UNIFORM_V1" / system / activation / "pi_uniform_fixed" / str(seed)
            metrics_path, vectors_path, checkpoint_path, proof_path = (folder / name for name in
                ("metrics.json", "predictions_test.npz", "checkpoint.pt", "pi_uniform_protocol_proof.json"))
            metrics = json.loads(metrics_path.read_text())
            proof = json.loads(proof_path.read_text())
            if (metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                    metrics["vectors_sha256"] != sha(vectors_path) or
                    metrics["system"] != system or metrics["activation"] != activation or
                    metrics["variant"] != "pi_uniform_fixed" or metrics["seed"] != seed or
                    metrics["test_used_for_selection"] or metrics["scientific_performance_result"] or
                    proof["config_sha256"] != sha(config_path) or
                    proof["uniform_wrapper_code_sha256"] != sha(root / "rebuttal/run_lrkz_q4_trained_pi_uniform.py") or
                    proof["training_code_sha256"] != sha(root / "rebuttal/run_exploratory_e03.py") or
                    proof["metrics_sha256"] != sha(metrics_path) or
                    proof["checkpoint_sha256"] != sha(checkpoint_path) or
                    proof["vectors_sha256"] != sha(vectors_path) or
                    proof["uniform_applied_at"] != ["training", "validation", "test"] or
                    proof["appendix_j_certified"] or proof["paper_faithful_result"]):
                raise ValueError(f"trained control lost protocol binding: {folder}")
            with np.load(vectors_path, allow_pickle=False) as saved:
                if not np.array_equal(saved["test_index"], test):
                    raise ValueError("test order changed")
                prediction = saved["prediction_std"]
            mse = float(np.mean((prediction - target) ** 2))
            physical = residual_mean(system, data, test, prediction)
            if not np.isclose(mse, metrics["standardized_test_mse"], rtol=0, atol=1e-10):
                raise ValueError("saved MSE differs from predictions")
            torch.manual_seed(seed)
            model = UniformPiGANR(x.shape[1], target.shape[1], projector, activation,
                                   adapter_scale=config["adapter_scales"][system])
            torch.manual_seed(seed)
            reference = PaperFaithfulGANR(x.shape[1], target.shape[1], projector, activation,
                                           adapter_scale=config["adapter_scales"][system])
            if any(not torch.equal(value, reference.state_dict()[key])
                   for key, value in model.state_dict().items()):
                raise ValueError("paired models do not share initial state")
            uniform_parameters = sum(parameter.numel() for parameter in model.parameters())
            reference_parameters = sum(parameter.numel() for parameter in reference.parameters())
            if uniform_parameters != reference_parameters:
                raise ValueError("uniform control changed model parameter count")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            with torch.no_grad():
                replay, aux = model(torch.from_numpy(x).double(), return_aux=True)
            replay_error = float(np.max(np.abs(replay.numpy() - prediction[:32])))
            if replay_error > 1e-10 or not torch.all(aux["pi"] == .5):
                raise ValueError("fixed-pi checkpoint replay differs")
            model.zero_grad(set_to_none=True)
            model(torch.from_numpy(x).double()).square().mean().backward()
            pi_gradient = model.pi_head.weight.grad
            if pi_gradient is not None and torch.any(pi_gradient != 0):
                raise ValueError("pi head unexpectedly influences fixed-pi prediction")
            previous = old_rows[(system, activation, seed)]
            old_metrics_path = (root / "rebuttal_runs" / config["source_cohort"] /
                                system / activation / "physics_true" / str(seed) / "metrics.json")
            old_metrics = json.loads(old_metrics_path.read_text())
            if (previous["metrics_sha256"] != sha(old_metrics_path) or
                    metrics["epochs_requested"] != old_metrics["epochs_requested"] or
                    metrics["batch_size"] != old_metrics["batch_size"] or
                    metrics["learning_rate"] != old_metrics["learning_rate"] or
                    metrics["model_code_sha256"] != old_metrics["model_code_sha256"]):
                raise ValueError("paired training budget or source code differs")
            rows.append({"system": system, "activation": activation, "seed": seed,
                         "test_count": len(test),
                         "physics_true_mse": previous["mse_std"],
                         "uniform_pi_mse": mse,
                         "uniform_minus_true_mse": mse - previous["mse_std"],
                         "physics_true_residual": previous["residual_mean"],
                         "uniform_pi_residual": physical,
                         "uniform_minus_true_residual": physical - previous["residual_mean"],
                         "replay_max_abs_difference": replay_error,
                         "total_parameters": uniform_parameters,
                         "pi_head_prediction_gradient_nonzero": False,
                         "metrics_sha256": sha(metrics_path),
                         "vectors_sha256": sha(vectors_path),
                         "proof_sha256": sha(proof_path)})
    summary = []
    for system, activation in config["settings"]:
        part = [row for row in rows if row["system"] == system]
        summary.append({"system": system, "activation": activation,
                        "mse_uniform_minus_true_mean": statistics.mean(
                            row["uniform_minus_true_mse"] for row in part),
                        "mse_uniform_minus_true_sample_sd": statistics.stdev(
                            row["uniform_minus_true_mse"] for row in part),
                        "mse_true_wins": sum(row["uniform_minus_true_mse"] > 0 for row in part),
                        "residual_uniform_minus_true_mean": statistics.mean(
                            row["uniform_minus_true_residual"] for row in part),
                        "residual_uniform_minus_true_sample_sd": statistics.stdev(
                            row["uniform_minus_true_residual"] for row in part),
                        "residual_true_wins": sum(row["uniform_minus_true_residual"] > 0 for row in part)})
    return {"status": "LRKZ_Q4_TRAINED_PI_UNIFORM_NINE_RUNS_VERIFIED_EXPLORATORY",
            "jobs": len(rows), "rows": rows, "summary": summary,
            "same_total_model_parameters": True,
            "pi_head_forward_active_in_uniform_variant": False,
            "rho_pi_supervision_used": False, "appendix_j_certified": False,
            "paper_faithful_result": False,
            "source_hashes": {"config": sha(config_path), "launcher": sha(launch_path),
                              "old_e03_verification": sha(old_path),
                              "verification_code": sha(Path(__file__))},
            "scope": "Paired trained control uses the same initialization, batch order and validation rule. Uniform pi is fixed throughout train/val/test, leaving pi_head inactive. Gate failure and missing physical target supervision preclude paper-faithful attribution."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
