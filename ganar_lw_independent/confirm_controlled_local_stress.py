"""One-shot locked test evaluation for the low-response local-guidance stress test."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from ganar_reproducibility.src.nonlinear_geometry.systems import ControlledImplicitSystem

from .controlled_local_stress import (KernelDescriptorGateAdapter, SYSTEM_KWARGS,
                                      VARIANTS, _jacobian, _sample_operating_sweep)
from .models.baselines import MatchedActivation


CONFIG = Path("configs/experiments/controlled_local_low_response_confirm.yaml")


def exact_descriptors(system, q, data, h):
    scores = []
    for direction in np.eye(8):
        qp, qm = q+h*direction, q-h*direction
        zp, _ = system.solve(qp)
        zm, _ = system.solve(qm)
        jp = _jacobian(system, qp, zp) / data["zscale"][None, :, None]
        jm = _jacobian(system, qm, zm) / data["zscale"][None, :, None]
        scores.append(np.sum(((jp-jm)/(2*h))**2, axis=(1,2)))
    scores = np.stack(scores, axis=1)
    train_mask = np.arange(len(data["qgeo"])) % 4 != 0
    total = scores.sum(axis=1)
    normalizer = data["scores"][train_mask].sum(axis=1).mean()
    rho = total/(total+normalizer)
    dominant = np.flatnonzero(np.diag(data["projector"]))
    pi0 = scores[:, dominant].sum(axis=1)/total
    return rho, np.stack((pi0, 1-pi0), axis=1)


def model_for(root, data, variant, seed, config):
    labels = config["training"]["prediction_labels"]
    scale = config["training"]["modulation_scale"]
    train_mask = np.arange(len(data["qgeo"])) % 4 != 0
    rho = data["rho"][train_mask].copy()
    pi = data["pi"][train_mask].copy()
    if variant == "shuffled":
        permutation = np.random.default_rng(20261118+seed).permutation(len(rho))
        rho, pi = rho[permutation], pi[permutation]
    elif variant == "physical_mean":
        rho[:] = rho.mean()
        pi[:] = pi.mean(axis=0)
    elif variant == "prediction_only":
        rho[:] = 0.5
        pi[:] = 0.5
    anchor = MatchedActivation(8, 8, "relu")
    anchor_path = root / "anchors" / str(labels) / str(seed) / "checkpoint.pt"
    anchor.load_state_dict(torch.load(anchor_path, map_location="cpu", weights_only=True))
    model = KernelDescriptorGateAdapter(anchor, data["projector"], scale,
                                        data["qgeo"][train_mask], rho, pi).double().eval()
    run_dir = (root / "runs/kernel_descriptor" / str(labels) / f"scale_{scale:g}"
               / "aux_0" / variant / str(seed))
    metrics = json.loads((run_dir / "metrics.json").read_text())
    if (metrics["epochs"] != config["training"]["epochs"] or
            metrics["trainable_parameters"] != 2048):
        raise ValueError(f"checkpoint protocol mismatch: {run_dir}")
    model.load_state_dict(torch.load(run_dir / "checkpoint.pt", map_location="cpu", weights_only=True))
    return model, metrics, run_dir


def summarize(values):
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "sd": float(arr.std(ddof=1)),
            "by_seed": arr.tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("ganar_lw_controlled_local_stress"))
    parser.add_argument("--external-seed", type=int, default=None)
    args = parser.parse_args()
    config = yaml.safe_load(CONFIG.read_text())
    if config["status"] != "locked_before_test_evaluation":
        raise ValueError("test protocol is not locked")
    root = args.root
    dataset_path = root / "dataset.npz"
    manifest = json.loads((root / "manifest.json").read_text())
    if hashlib.sha256(dataset_path.read_bytes()).hexdigest() != manifest["dataset_sha256"]:
        raise ValueError("dataset hash mismatch")
    data = np.load(dataset_path, allow_pickle=False)
    system = ControlledImplicitSystem(**SYSTEM_KWARGS)
    if args.external_seed is None:
        qtest, ztest = data["qtest"], data["ztest"]
    else:
        qtest = _sample_operating_sweep(system, 1000, args.external_seed)
        ztest, _ = system.solve(qtest)
    rho_test, pi_test = exact_descriptors(system, qtest, data, 0.05)
    mask = rho_test <= config["primary_test_stratum"]["threshold"]
    if int(mask.sum()) < config["primary_test_stratum"]["minimum_test_samples"]:
        raise ValueError("primary stratum has too few test cases")
    all_rows = []
    vectors = {"qtest": qtest, "ztest": ztest,
               "rho_test": rho_test, "pi_test": pi_test, "primary_mask": mask}
    x = torch.as_tensor(qtest, dtype=torch.float64)
    target = (ztest-data["zmean"])/data["zscale"]
    train_mask = np.arange(len(data["qgeo"])) % 4 != 0
    mean_rho = float(data["rho"][train_mask].mean())
    mean_pi = data["pi"][train_mask].mean(axis=0)
    for seed in (0,1,2):
        for variant in VARIANTS:
            model, training, run_dir = model_for(root, data, variant, seed, config)
            with torch.no_grad():
                prediction = model(x)
                natural_rho = model.last["rho"].clone()
                natural_pi = model.last["pi"].clone()
                interventions = {"natural": prediction}
                if variant == "physical":
                    interventions["physical_mean"] = model(
                        x, rho_override=torch.full_like(natural_rho, mean_rho),
                        pi_override=torch.as_tensor(mean_pi, dtype=x.dtype).expand_as(natural_pi))
                    interventions["sample_shuffled"] = model(
                        x, rho_override=natural_rho.roll(1, dims=0),
                        pi_override=natural_pi.roll(1, dims=0))
                    interventions["sample_and_channel_swapped"] = model(
                        x, rho_override=natural_rho.roll(1, dims=0),
                        pi_override=natural_pi.roll(1, dims=0).flip(1))
            row = {"variant": variant, "seed": seed,
                   "validation_mse": training["val_mse"],
                   "heldout_rho_rmse": training["rho_rmse_heldout"],
                   "heldout_pi_rmse": training["pi_rmse_heldout"],
                   "modulation_gate_rms_ratio": training["modulation_gate_rms_ratio"],
                   "checkpoint_sha256": hashlib.sha256((run_dir/"checkpoint.pt").read_bytes()).hexdigest()}
            for label, tensor in interventions.items():
                pred = tensor.numpy()
                error = ((pred-target)**2).mean(axis=1)
                z = pred*data["zscale"]+data["zmean"]
                residual = (system.residual(z, qtest)**2).mean(axis=1)
                row[label] = {"full_mse": float(error.mean()),
                              "primary_mse": float(error[mask].mean()),
                              "full_residual_rms": float(np.sqrt(residual.mean())),
                              "primary_residual_rms": float(np.sqrt(residual[mask].mean()))}
                vectors[f"prediction_{variant}_{seed}_{label}"] = pred
            all_rows.append(row)
            print(variant,seed,row["natural"]["primary_mse"],flush=True)
    summary = {"protocol": config["protocol"], "dataset_sha256": manifest["dataset_sha256"],
               "external_seed": args.external_seed,
               "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
               "primary_test_count": int(mask.sum()), "full_test_count":len(mask),
               "rows":all_rows,"comparisons":{}}
    physical = sorted([r for r in all_rows if r["variant"]=="physical"],key=lambda r:r["seed"])
    for variant in VARIANTS[1:]:
        control = sorted([r for r in all_rows if r["variant"]==variant],key=lambda r:r["seed"])
        deltas = [a["natural"]["primary_mse"]-b["natural"]["primary_mse"]
                  for a,b in zip(physical,control)]
        summary["comparisons"][variant] = {"primary_mse_delta":summarize(deltas),
                                            "primary_mse_wins":int(np.sum(np.asarray(deltas)<0))}
    summary["success_rule_pass"] = summary["comparisons"]["physical_mean"]["primary_mse_wins"] == 3
    out = (root / "confirmation" if args.external_seed is None
           else root / f"confirmation_external_{args.external_seed}")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/"test_vectors.npz", **vectors)
    (out/"results.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("primary stratum", int(mask.sum()), "success", summary["success_rule_pass"])


if __name__ == "__main__":
    main()
