"""Independently replay paired revised-geometry training and both test metrics."""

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
from rebuttal.run_g1_revised_supervision_v9 import STATUS, sha


VARIANTS = ("revised_no_aux", "revised_rho_pi_aux")
SEEDS = (0, 1, 2)


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / "configs/g1_revised_exact_trace_supervision_v9.json"
    config = json.loads(config_path.read_text())
    dataset_path = root / config["dataset"]
    target_path = root / config["geometry_targets"]
    target_verification_path = root / config["target_verification"]
    development_path = root / config["development_lock"]
    target_verification = json.loads(target_verification_path.read_text())
    if (config["variants"] != list(VARIANTS) or config["seeds"] != list(SEEDS) or
            config["test_used_for_selection"] or config["paper_faithful_result_allowed"] or
            target_verification["status"] != "PASS_E04J_IEEE_V8_EXACT_TRACE_TRAIN_TARGETS_NOT_CERTIFIED" or
            target_verification["source_hashes"]["geometry_targets"] != sha(target_path)):
        raise ValueError("V9 source targets or paired protocol changed")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z = dataset["q"], dataset["z"]
        train, val, test = (dataset[key].astype(int) for key in ("train", "val", "test"))
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
        z_mean, z_scale = dataset["z_mean"], dataset["z_scale"]
        retained, removed = (dataset[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = dataset["fixed_output_values"]
        target_std = ((z[test] - z_mean) / z_scale).astype(np.float32)
    with np.load(target_path, allow_pickle=False) as targets:
        center_indices, centers = targets["center_indices"], targets["centers"]
        rho_target, pi_target, projector = (targets[key] for key in
                                             ("rho", "pi", "projector"))
    if (not np.isin(center_indices, train).all() or
            np.intersect1d(center_indices, val).size or
            np.intersect1d(center_indices, test).size or
            not np.array_equal(centers, q[center_indices])):
        raise ValueError("V9 auxiliary geometry targets leak outside training")
    system = make_system("ieee118_acpf")
    x_center = ((centers - q_mean) / q_scale).astype(np.float64)
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            folder = root / "rebuttal_runs/G1_REVISED_EXACT_TRACE_V9" / variant / str(seed)
            metrics_path, checkpoint, vectors = (folder / name for name in
                                                  ("metrics.json", "checkpoint.pt", "predictions_test.npz"))
            metrics = json.loads(metrics_path.read_text())
            if (metrics["status"] != STATUS or metrics["variant"] != variant or
                    metrics["seed"] != seed or metrics["system"] != "ieee118_acpf" or
                    metrics["protocol_id"] != config["protocol_id"] or
                    metrics["source_hashes"]["config"] != sha(config_path) or
                    metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                    metrics["source_hashes"]["geometry_targets"] != sha(target_path) or
                    metrics["source_hashes"]["target_verification"] != sha(target_verification_path) or
                    metrics["source_hashes"]["development_lock"] != sha(development_path) or
                    metrics["source_hashes"]["checkpoint"] != sha(checkpoint) or
                    metrics["source_hashes"]["prediction_vectors"] != sha(vectors) or
                    metrics["source_hashes"]["code"] != sha(root / "rebuttal/run_g1_revised_supervision_v9.py") or
                    metrics["test_used_for_selection"] or metrics["paper_faithful_result"] or
                    metrics["geometry_targets_certified"] or
                    metrics["geometry_gate_status"] != "NOT_CERTIFIED" or
                    metrics["train_count"] != 20000 or metrics["val_count"] != 2000 or
                    metrics["test_count"] != 2000 or metrics["geometry_target_count"] != 1024 or
                    metrics["adapter_scale"] != .01 or metrics["tf32_allowed"]):
                raise ValueError(f"V9 run artifact is not protocol-bound: {folder}")
            expected_rho_weight = config["rho_loss_weight"] if variant == "revised_rho_pi_aux" else 0
            expected_pi_weight = config["pi_loss_weight"] if variant == "revised_rho_pi_aux" else 0
            if (metrics["rho_loss_weight"] != expected_rho_weight or
                    metrics["pi_loss_weight"] != expected_pi_weight):
                raise ValueError(f"V9 auxiliary weights differ from pre-outcome config: {folder}")
            with np.load(vectors, allow_pickle=False) as saved:
                if not np.array_equal(saved["test_index"], test):
                    raise ValueError("V9 test index order differs")
                prediction = saved["prediction_std"]
                full_prediction = saved["physical_prediction"]
                saved_residual = saved["physical_residuals"]
            if (prediction.shape != (2000, 180) or full_prediction.shape != (2000, 181) or
                    not np.allclose(full_prediction[:, removed], fixed, rtol=0, atol=1e-12) or
                    not np.allclose(full_prediction[:, retained], prediction * z_scale + z_mean,
                                    rtol=0, atol=1e-10)):
                raise ValueError("V9 predictions violate the reduced-output protocol")
            mse = float(np.mean((prediction - target_std) ** 2))
            residuals = np.asarray([
                np.linalg.norm(system.residual(state, parameter)) /
                math.sqrt(system.state_dimension)
                for state, parameter in zip(full_prediction, q[test])])
            if (not np.allclose(residuals, saved_residual, rtol=0, atol=1e-10) or
                    not np.isclose(mse, metrics["standardized_test_mse"], rtol=0, atol=1e-10) or
                    not np.isclose(residuals.mean(), metrics["physical_residual_mean"],
                                   rtol=0, atol=1e-10)):
                raise ValueError(f"V9 MSE or residual differs from saved predictions: {folder}")
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (payload["status"] != STATUS or payload["variant"] != variant or
                    payload["seed"] != seed):
                raise ValueError("V9 checkpoint identity differs from metrics")
            model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
            model.load_state_dict(payload["state_dict"])
            model = model.double().eval()
            with torch.no_grad():
                _, aux = model(torch.as_tensor(x_center), return_aux=True)
                rho_prediction, pi_prediction = aux["rho"].numpy(), aux["pi"].numpy()
            rho_mse = float(np.mean((rho_prediction - rho_target) ** 2))
            pi_hellinger = float(.5 * np.mean(np.sum(
                (np.sqrt(pi_prediction) - np.sqrt(pi_target)) ** 2, axis=1)))
            if (not np.isclose(rho_mse, metrics["train_center_rho_target_mse"],
                               rtol=0, atol=1e-10) or
                    not np.isclose(pi_hellinger, metrics["train_center_pi_target_hellinger"],
                                   rtol=0, atol=1e-10)):
                raise ValueError(f"V9 auxiliary target fit differs from checkpoint: {folder}")
            rows.append({"variant": variant, "seed": seed,
                         "test_mse_std": mse,
                         "physical_residual_mean": float(residuals.mean()),
                         "best_val": metrics["best_val"],
                         "best_epoch": metrics["best_epoch"],
                         "train_center_rho_target_mse": rho_mse,
                         "train_center_pi_target_hellinger": pi_hellinger,
                         "training_wall_sec": metrics["training_wall_sec"],
                         "total_parameters": metrics["total_parameters"],
                         "trainable_parameters": metrics["trainable_parameters"],
                         "metrics_sha256": sha(metrics_path),
                         "checkpoint_sha256": sha(checkpoint),
                         "prediction_vectors_sha256": sha(vectors)})
    by_variant = {}
    for variant in VARIANTS:
        members = [row for row in rows if row["variant"] == variant]
        by_variant[variant] = {
            "mse_mean": statistics.mean(row["test_mse_std"] for row in members),
            "mse_sample_sd": statistics.stdev(row["test_mse_std"] for row in members),
            "residual_mean": statistics.mean(row["physical_residual_mean"] for row in members),
            "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in members),
            "rho_target_mse_mean": statistics.mean(row["train_center_rho_target_mse"] for row in members),
            "pi_target_hellinger_mean": statistics.mean(row["train_center_pi_target_hellinger"] for row in members),
        }
    paired = []
    for seed in SEEDS:
        old = next(row for row in rows if row["variant"] == "revised_no_aux" and row["seed"] == seed)
        new = next(row for row in rows if row["variant"] == "revised_rho_pi_aux" and row["seed"] == seed)
        if (old["total_parameters"] != new["total_parameters"] or
                old["trainable_parameters"] != new["trainable_parameters"]):
            raise ValueError("V9 paired variants have different model capacity")
        paired.append({"seed": seed,
                       "aux_minus_no_aux_mse": new["test_mse_std"] - old["test_mse_std"],
                       "aux_minus_no_aux_residual": new["physical_residual_mean"] - old["physical_residual_mean"],
                       "aux_minus_no_aux_best_val": new["best_val"] - old["best_val"]})
    report = {"status": "G1_REVISED_EXACT_TRACE_6_RUNS_MSE_RESIDUAL_VERIFIED_NOT_PAPER_CLAIM",
              "system": "ieee118_acpf", "variants": list(VARIANTS),
              "seeds": list(SEEDS), "jobs": len(rows),
              "same_projector_and_capacity": True,
              "geometry_targets_certified": False,
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "rows": rows, "by_variant": by_variant,
              "paired_differences": paired,
              "source_hashes": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "geometry_targets": sha(target_path),
                                "target_verification": sha(target_verification_path),
                                "code": sha(Path(__file__))},
              "scope": "Exact same rank-5 projector, Eq9-14 candidate capacity and paired seeds, with only train-only rho/pi auxiliary loss toggled. Test MSE, physical residual and train-target fit are independently replayed; failed Appendix J and G2 prohibit Full GA-NAR claims."}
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
                      "by_variant": report["by_variant"]}, indent=2))


if __name__ == "__main__":
    main()
