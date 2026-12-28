"""Check active-pi-target controls against frozen physical-target V9 seeds."""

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


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_q4_active_pi_target_v13.json"
    config = json.loads(config_path.read_text())
    reference_config_path = root / "configs/g1_revised_exact_trace_supervision_v9.json"
    reference_config = json.loads(reference_config_path.read_text())
    for field in ("dataset", "geometry_targets", "target_verification", "development_lock",
                  "system", "activation", "seeds", "epochs", "early_stop_patience",
                  "train_batch_size", "auxiliary_center_batch_size", "learning_rate",
                  "weight_decay", "gradient_clip_norm", "adapter_scale",
                  "rho_loss_weight", "pi_loss_weight", "validation_selection_metric"):
        if config[field] != reference_config[field]:
            raise ValueError(f"V13 budget differs from V9 physical-target reference: {field}")
    dataset_path = root / config["dataset"]
    geometry_path = root / config["geometry_targets"]
    external_path = root / "rebuttal_runs/LRKZ_Q2_EXTERNAL_EXACT_TRACE_V12/external_geometry_targets.npz"
    external_verified = json.loads((root / "audits/lrkz_q2_exact_trace_probe_verification.json").read_text())
    if (external_verified["status"] != "PASS_LRKZ_Q2_V11_V12_EXACT_TRACE_PROBES" or
            external_verified["reports"][1]["source_hashes"]["targets"] != sha(external_path)):
        raise ValueError("external exact-trace target bank lost verification")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z, test = data["q"], data["z"], data["test"].astype(int)
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(geometry_path, allow_pickle=False) as geometry:
        projector = geometry["projector"]
    with np.load(external_path, allow_pickle=False) as external:
        external_q, external_pi = external["q"], external["pi"]
    x_external = ((external_q - q_mean) / q_scale).astype(np.float32)
    target_std = ((z[test] - z_mean) / z_scale).astype(np.float32)
    x_test = ((q[test[:128]] - q_mean) / q_scale).astype(np.float32)
    system = make_system("ieee118_acpf")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for seed in config["seeds"]:
        folder = root / "rebuttal_runs/LRKZ_Q4_ACTIVE_PI_TARGET_V13" / str(seed)
        metrics_path, vectors_path, checkpoint_path = (folder / name for name in
            ("metrics.json", "predictions_test.npz", "checkpoint.pt"))
        metrics = json.loads(metrics_path.read_text())
        reference_folder = root / "rebuttal_runs/G1_REVISED_EXACT_TRACE_V9/revised_rho_pi_aux" / str(seed)
        reference_metrics_path = reference_folder / "metrics.json"
        reference_metrics = json.loads(reference_metrics_path.read_text())
        if (metrics["status"] != "LRKZ_Q4_ACTIVE_PI_UNIFORM_TARGET_EXPLORATORY_GATE_FAILED" or
                metrics["seed"] != seed or metrics["variant"] != config["new_variant"] or
                metrics["source_hashes"]["config"] != sha(config_path) or
                metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                metrics["source_hashes"]["geometry_targets"] != sha(geometry_path) or
                metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                metrics["source_hashes"]["prediction_vectors"] != sha(vectors_path) or
                metrics["source_hashes"]["reference_training_code"] != sha(root / "rebuttal/run_g1_revised_supervision_v9.py") or
                metrics["source_hashes"]["code"] != sha(root / "rebuttal/run_lrkz_q4_active_pi_target.py") or
                metrics["test_used_for_selection"] or metrics["rho_pi_targets_certified"] or
                metrics["paper_faithful_result"] or
                not math.isfinite(metrics["first_pi_gradient_norm"]) or
                metrics["first_pi_gradient_norm"] <= 0 or
                metrics["total_parameters"] != reference_metrics["total_parameters"] or
                metrics["trainable_parameters"] != reference_metrics["trainable_parameters"] or
                reference_metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                reference_metrics["source_hashes"]["geometry_targets"] != sha(geometry_path) or
                reference_metrics["variant"] != config["reference_variant"]):
            raise ValueError(f"active control or paired reference lost protocol binding: seed {seed}")
        with np.load(vectors_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["test_index"], test):
                raise ValueError("V13 saved test IDs differ")
            prediction = saved["prediction_std"]
            full_prediction = saved["physical_prediction"]
            residuals = saved["physical_residuals"]
        if (not np.allclose(full_prediction[:, retained], prediction * z_scale + z_mean,
                            atol=1e-10, rtol=0) or
                not np.allclose(full_prediction[:, removed], fixed, atol=1e-12, rtol=0)):
            raise ValueError("V13 prediction output reconstruction differs")
        mse = float(np.mean((prediction - target_std) ** 2))
        physical = np.asarray([
            np.linalg.norm(system.residual(state, parameter)) / math.sqrt(system.state_dimension)
            for state, parameter in zip(full_prediction, q[test])])
        if (not np.allclose(physical, residuals, atol=1e-10, rtol=0) or
                abs(mse - metrics["standardized_test_mse"]) > 1e-10 or
                abs(float(physical.mean()) - metrics["physical_residual_mean"]) > 1e-10):
            raise ValueError("V13 reported test metrics differ from physical vectors")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
        model.load_state_dict(payload["state_dict"], strict=True)
        model = model.double().eval()
        with torch.no_grad():
            replay = model(torch.from_numpy(x_test).double()).numpy()
            _, external_aux = model(torch.from_numpy(x_external).double(), return_aux=True)
        if not np.allclose(replay, prediction[:128], atol=1e-10, rtol=0):
            raise ValueError("V13 checkpoint fails frozen test prediction replay")
        pi_external = external_aux["pi"].numpy()
        external_hellinger = float(.5 * np.mean(np.sum(
            (np.sqrt(pi_external) - np.sqrt(external_pi)) ** 2, axis=1)))
        reference_external = next(row for row in json.loads((
            root / "rebuttal_runs/LRKZ_Q2_EXTERNAL_EXACT_TRACE_V12/summary.json").read_text())["model_rows"]
                                  if row["variant"] == config["reference_variant"] and row["seed"] == seed)
        rows.append({"seed": seed,
                     "physical_target_mse": reference_metrics["standardized_test_mse"],
                     "uniform_target_mse": mse,
                     "uniform_minus_physical_mse": mse - reference_metrics["standardized_test_mse"],
                     "physical_target_residual": reference_metrics["physical_residual_mean"],
                     "uniform_target_residual": float(physical.mean()),
                     "uniform_minus_physical_residual": float(physical.mean() - reference_metrics["physical_residual_mean"]),
                     "physical_target_external_pi_hellinger": reference_external["pi_hellinger"],
                     "uniform_target_external_pi_hellinger": external_hellinger,
                     "first_pi_gradient_norm": metrics["first_pi_gradient_norm"],
                     "metrics_sha256": sha(metrics_path),
                     "vectors_sha256": sha(vectors_path),
                     "checkpoint_sha256": sha(checkpoint_path),
                     "reference_metrics_sha256": sha(reference_metrics_path)})
    return {"status": "LRKZ_Q4_ACTIVE_PI_TARGET_THREE_SEEDS_VERIFIED_EXPLORATORY",
            "seeds": config["seeds"], "rows": rows,
            "mean_uniform_minus_physical_mse": statistics.mean(row["uniform_minus_physical_mse"] for row in rows),
            "sample_sd_uniform_minus_physical_mse": statistics.stdev(row["uniform_minus_physical_mse"] for row in rows),
            "mean_uniform_minus_physical_residual": statistics.mean(row["uniform_minus_physical_residual"] for row in rows),
            "sample_sd_uniform_minus_physical_residual": statistics.stdev(row["uniform_minus_physical_residual"] for row in rows),
            "physical_target_mse_wins": sum(row["uniform_minus_physical_mse"] > 0 for row in rows),
            "physical_target_residual_wins": sum(row["uniform_minus_physical_residual"] > 0 for row in rows),
            "physical_target_external_pi_hellinger_wins": sum(
                row["physical_target_external_pi_hellinger"] < row["uniform_target_external_pi_hellinger"]
                for row in rows),
            "same_total_and_trainable_parameters": True,
            "all_pi_heads_active": True,
            "appendix_j_certified": False,
            "paper_faithful_result": False,
            "source_hashes": {"config": sha(config_path), "reference_config": sha(reference_config_path),
                              "dataset": sha(dataset_path), "geometry_targets": sha(geometry_path),
                              "external_targets": sha(external_path),
                              "verification_code": sha(Path(__file__))},
            "scope": "Three paired IEEE seeds, same active pi head and rho target, uniform versus physical pi auxiliary target. Test metrics and external target fidelity are independently replayed. Failed Appendix J limits conclusions to revised exploratory method."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("status", "mean_uniform_minus_physical_mse",
                       "mean_uniform_minus_physical_residual",
                       "physical_target_mse_wins", "physical_target_residual_wins",
                       "physical_target_external_pi_hellinger_wins")}, indent=2))


if __name__ == "__main__":
    main()
