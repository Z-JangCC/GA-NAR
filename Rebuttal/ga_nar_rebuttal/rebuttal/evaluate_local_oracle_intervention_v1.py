"""Frozen V99 physical-model rho/pi interventions on exact validation targets."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stats(values: np.ndarray) -> dict:
    return {"mean": float(np.mean(values)), "sd": float(np.std(values)),
            "p50": float(np.median(values)), "p90": float(np.quantile(values, .9))}


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def evaluate(workspace: Path, root: Path, oracle_root: Path, out_root: Path,
             system: str, seed: int) -> dict:
    config_path = root / "configs/local_oracle_validation_v1.json"
    config = json.loads(config_path.read_text())
    activation = config["activation_by_system"][system]
    v99_path = root / "configs/lrkz_exact_trace_training_v99.json"
    v99 = json.loads(v99_path.read_text())
    source = json.loads((root / v99["source_training_data_protocol"]).read_text())
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    bank_path = root / v99["target_root"] / system / "targets.npz"
    target_path = oracle_root / system / "targets.npz"
    target_summary_path = target_path.with_name("summary.json")
    target_summary = json.loads(target_summary_path.read_text())
    if (target_summary["sources"]["targets"] != sha(target_path) or
            target_summary["sources"]["dataset"] != sha(dataset_path) or
            target_summary["sources"]["exact_bank"] != sha(bank_path) or
            target_summary["sources"]["config"] != sha(config_path)):
        raise ValueError("validation oracle provenance changed")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        norm = {key: dataset[key] for key in dataset.files
                if key in {"z_mean", "z_scale", "retained_output_indices",
                           "removed_output_indices", "fixed_output_values",
                           "original_output_dimension"}}
    with np.load(bank_path, allow_pickle=False) as bank:
        projector = bank["projectors"][0]
        n = len(bank["rho"])
        split = np.random.default_rng(v99["geometry_split_seed"] + seed).permutation(n)
        train_geometry = split[:int(v99["geometry_center_train_fraction"] * n)]
        rho_mean = float(bank["rho"][train_geometry].mean())
        pi_mean = bank["pi"][0, train_geometry].mean(axis=0)
    with np.load(target_path, allow_pickle=False) as targets:
        q, x, y = targets["q"], targets["x"], targets["y"]
        true_rho, true_pi = targets["rho"], targets["pi"]
        indices = targets["indices"]
    folder = root / "rebuttal_runs/LRKZ_EXACT_TRACE_TRAIN_V99" / system / activation / "physics_true" / str(seed)
    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
    metric = json.loads(metric_path.read_text())
    if (metric["status"] != "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT" or
            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
            metric["source_hashes"]["exact_targets"] != sha(bank_path) or
            metric["system"] != system or metric["activation"] != activation or
            metric["variant"] != "physics_true" or metric["seed"] != seed):
        raise ValueError("frozen V99 physical checkpoint mismatch")
    model = CalibratedGANR(x.shape[1], y.shape[1], projector, activation,
                           adapter_scale=v99["stage_b"]["adapter_scale"],
                           allocation_temperature=1.0)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["state_dict"], strict=True)
    model = model.double().eval()
    xt = torch.as_tensor(x, dtype=torch.float64)
    rho_oracle = torch.as_tensor(true_rho, dtype=torch.float64)
    pi_oracle = torch.as_tensor(true_pi, dtype=torch.float64)
    rho_mean_tensor = torch.full_like(rho_oracle, rho_mean)
    pi_mean_tensor = torch.as_tensor(pi_mean, dtype=torch.float64).expand_as(pi_oracle)
    with torch.no_grad():
        natural, auxiliary = model(xt, return_aux=True, return_diagnostics=True)
        rho_hat, pi_hat = auxiliary["rho"].clone(), auxiliary["pi"].clone()
        natural_diagnostics = model.last_diagnostics
        controls = {
            "mean": {"rho": rho_mean_tensor, "pi": pi_mean_tensor},
            "predicted": {"rho": rho_hat, "pi": pi_hat},
            "oracle": {"rho": rho_oracle, "pi": pi_oracle},
            "predicted_rho_oracle_pi": {"rho": rho_hat, "pi": pi_oracle},
            "oracle_rho_predicted_pi": {"rho": rho_oracle, "pi": pi_hat},
            "mean_rho_oracle_pi": {"rho": rho_mean_tensor, "pi": pi_oracle},
            "oracle_rho_mean_pi": {"rho": rho_oracle, "pi": pi_mean_tensor},
            "mean_rho_predicted_pi": {"rho": rho_mean_tensor, "pi": pi_hat},
            "predicted_rho_mean_pi": {"rho": rho_hat, "pi": pi_mean_tensor},
        }
        predictions = {}
        ratios = {}
        for name, values in controls.items():
            pred = model(xt, controls=values, return_diagnostics=True)
            predictions[name] = pred.numpy()
            ratios[name] = [float((diag["modulation"].square().mean().sqrt() /
                                   diag["base_gate"].square().mean().sqrt()).cpu())
                            for diag in model.last_diagnostics]
    if not np.allclose(natural.numpy(), predictions["predicted"], atol=1e-10, rtol=0):
        raise ValueError("explicit predicted-control replay changed the model output")
    yy = np.asarray(y, dtype=np.float64)
    mean_pred = predictions["mean"]
    e = mean_pred - yy
    physics = make_system(system)
    output = out_root / system / activation / str(seed)
    output.mkdir(parents=True, exist_ok=False)
    vectors = {"indices": indices, "q": q, "target_std": yy,
               "rho_oracle": true_rho, "pi_oracle": true_pi,
               "rho_predicted": rho_hat.numpy(), "pi_predicted": pi_hat.numpy(),
               "rho_train_mean": np.asarray(rho_mean), "pi_train_mean": pi_mean,
               "prediction_natural": natural.numpy()}
    summaries = {}
    for name, pred in predictions.items():
        delta = pred - mean_pred
        cross_raw = 2 * np.sum(e * delta, axis=1)
        quadratic_raw = np.sum(delta * delta, axis=1)
        se_mean = np.mean((mean_pred-yy)**2, axis=1)
        se = np.mean((pred-yy)**2, axis=1)
        identity_error = (cross_raw+quadratic_raw)/yy.shape[1] - (se-se_mean)
        if np.max(np.abs(identity_error)) > 1e-10:
            raise ValueError(f"error decomposition identity failed: {name}")
        physical = pred*norm["z_scale"]+norm["z_mean"]
        if system == "ieee118_acpf":
            full = np.empty((len(q), int(norm["original_output_dimension"])))
            full[:, norm["retained_output_indices"].astype(int)] = physical
            full[:, norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
            physical = full
        residual = np.asarray([np.linalg.norm(physics.residual(z, parameter)) /
                               math.sqrt(physics.state_dimension)
                               for z, parameter in zip(physical, q)])
        correction_norm = np.sqrt(np.sum(delta**2, axis=1))
        error_norm = np.sqrt(np.sum(e**2, axis=1))
        aligned = -np.sum(e*delta, axis=1) / np.maximum(
            error_norm*correction_norm, 1e-30)
        aligned[correction_norm < 1e-12] = np.nan
        vectors.update({f"prediction_{name}": pred,
                        f"cross_{name}": cross_raw,
                        f"quadratic_{name}": quadratic_raw,
                        f"se_{name}": se,
                        f"residual_{name}": residual})
        summaries[name] = {"mse": float(se.mean()),
                           "residual_mean": float(residual.mean()),
                           "residual_rms": float(np.sqrt(np.mean(residual**2))),
                           "cross_mse": float(np.mean(cross_raw)/yy.shape[1]),
                           "quadratic_mse": float(np.mean(quadratic_raw)/yy.shape[1]),
                           "beneficial_fraction": float(np.mean(se < se_mean)),
                           "alignment_mean": float(np.nanmean(aligned))
                                if np.isfinite(aligned).any() else None,
                           "modulation_gate_rms_ratio": ratios[name]}
    vector_path = output / "vectors.npz"
    np.savez_compressed(vector_path, **vectors)
    result = {"protocol": config["protocol"], "system": system,
              "activation": activation, "seed": seed, "n": len(q),
              "rho_pred_rmse": float(np.mean((rho_hat.numpy()-true_rho)**2)**.5),
              "pi_pred_rmse": float(np.mean((pi_hat.numpy()-true_pi)**2)**.5),
              "rho_pred_sd": float(rho_hat.numpy().std()),
              "pi_pred_sd": float(pi_hat.numpy()[:,0].std()),
              "rho_oracle_sd": float(true_rho.std()),
              "pi_oracle_sd": float(true_pi[:,0].std()),
              "rho_pred_oracle_corr": _corr(rho_hat.numpy(), true_rho),
              "pi_pred_oracle_corr": _corr(pi_hat.numpy()[:,0], true_pi[:,0]),
              "rho_train_mean": rho_mean, "pi_train_mean": pi_mean.tolist(),
              "summaries": summaries,
              "sources": {"config": sha(config_path), "checkpoint": sha(checkpoint_path),
                          "training_metrics": sha(metric_path), "validation_targets": sha(target_path),
                          "vectors": sha(vector_path), "evaluator": sha(Path(__file__))}}
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for key in ("workspace", "root", "oracle", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    result = evaluate(args.workspace.resolve(), args.root.resolve(),
                      args.oracle.resolve(), args.out.resolve(),
                      args.system, args.seed)
    print(json.dumps({"system": result["system"], "seed": result["seed"],
                      "rho_rmse": result["rho_pred_rmse"],
                      "pi_rmse": result["pi_pred_rmse"],
                      "mean_mse": result["summaries"]["mean"]["mse"],
                      "predicted_mse": result["summaries"]["predicted"]["mse"],
                      "oracle_mse": result["summaries"]["oracle"]["mse"]}, indent=2))


if __name__ == "__main__":
    main()
