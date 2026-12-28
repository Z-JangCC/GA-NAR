"""Quantify train-only target contrast and validation-only gain sensitivity."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from rebuttal.model_v121 import ContrastCalibratedGANR
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.train_lrkz_shared_backbone_v119 import data_for, physical_residual, standardized


GAINS = (.25, .5, 1.0, 2.0)
VARIANTS = ("physics_true", "projector_random", "allocation_uniform_exact")


def contrast(values: np.ndarray, mean: float, sd: float, gain: float) -> np.ndarray:
    z = np.clip((values - mean) / max(sd, 1e-8), -2, 2)
    logit = math.log(mean / (1 - mean))
    return 1 / (1 + np.exp(-(logit + gain * z)))


def audit(workspace: Path, root: Path) -> dict:
    cfg = json.loads((root / "configs/lrkz_contrast_allocation_pilot_v121.json").read_text())
    base_cfg = json.loads((root / cfg["source_shared_backbone_protocol"]).read_text())
    prior = json.loads((root / base_cfg["source_training_protocol"]).read_text())
    torch.set_num_threads(4)
    target_rows = []
    for system in ("ieee118_acpf", "nonlinear_heat_fem"):
        with np.load(root / prior["target_root"] / system / "targets.npz",
                     allow_pickle=False) as bank:
            pi = bank["pi"][0, :, 0]
        split = np.random.default_rng(prior["geometry_split_seed"]).permutation(len(pi))
        train = pi[split[:int(prior["geometry_center_train_fraction"] * len(pi))]]
        mean, sd = float(train.mean()), float(train.std())
        target_rows.append({
            "system": system, "original_train_target_sd": sd,
            "train_target_mean": mean,
            "calibrated_sd_by_gain": {
                str(gain): float(contrast(train, mean, sd, gain).std())
                for gain in GAINS
            },
        })
    norm, dataset_path = data_for(workspace, root, prior, "ieee118_acpf")
    x, y, _, val_ids = standardized(norm)
    probe_ids = val_ids[:cfg["validation_physics_count"]]
    with np.load(root / prior["target_root"] / "ieee118_acpf" / "targets.npz",
                 allow_pickle=False) as bank:
        projectors = bank["projectors"]
    rows = []
    for variant in VARIANTS:
        folder = (root / "rebuttal_runs/LRKZ_CONTRAST_ALLOCATION_PILOT_V121" /
                  "ieee118_acpf/swiglu" / variant / "0")
        metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
        metric = json.loads(metric_path.read_text())
        if (metric["source_hashes"]["checkpoint"] != sha(checkpoint_path)
                or metric["source_hashes"]["dataset"] != sha(dataset_path)):
            raise ValueError("V121 source changed")
        model = ContrastCalibratedGANR(
            x.shape[1], y.shape[1],
            projectors[1 if variant == "projector_random" else 0], "swiglu",
            adapter_scale=cfg["adapter_scale"], allocation_temperature=1.0,
            allocation_mean=metric["allocation_train_mean"],
            allocation_sd=metric["allocation_train_sd"],
            allocation_gain=cfg["allocation_gain"],
            exact_uniform=variant == "allocation_uniform_exact")
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu",
                                         weights_only=True)["state_dict"], strict=True)
        model.eval()
        source_path = (root / "rebuttal_runs/LRKZ_EXACT_TRACE_TRAIN_V99" /
                       "ieee118_acpf/swiglu" / variant / "0/checkpoint.pt")
        source_model = CalibratedGANR(
            x.shape[1], y.shape[1],
            projectors[1 if variant == "projector_random" else 0], "swiglu",
            adapter_scale=cfg["adapter_scale"], allocation_temperature=1.0)
        source_model.load_state_dict(torch.load(source_path, map_location="cpu",
                                                weights_only=True)["state_dict"], strict=True)
        source_model.eval()
        with torch.no_grad():
            source_pred = source_model(torch.as_tensor(x[val_ids]))
            source_mse = float((source_pred - torch.as_tensor(y[val_ids])).square().mean())
        source_residual = physical_residual(
            source_model, x[probe_ids], norm["q"][probe_ids], norm,
            "ieee118_acpf", "cpu")
        candidates = []
        for gain in GAINS:
            model.allocation_gain = gain
            with torch.no_grad():
                pred, aux = model(torch.as_tensor(x[val_ids]), return_aux=True)
                mse = float((pred - torch.as_tensor(y[val_ids])).square().mean())
            residual = physical_residual(model, x[probe_ids], norm["q"][probe_ids],
                                         norm, "ieee118_acpf", "cpu")
            candidates.append({
                "gain": gain, "validation_mse": mse,
                "validation_residual": residual,
                "realized_pi_sd": float(aux["pi"][:, 0].std().item()),
                "realized_pi_range": [
                    float(aux["pi"][:, 0].min()), float(aux["pi"][:, 0].max())
                ],
            })
        rows.append({
            "variant": variant, "checkpoint_sha256": sha(checkpoint_path),
            "source_v99_checkpoint_sha256": sha(source_path),
            "source_v99_validation_mse": source_mse,
            "source_v99_validation_residual": source_residual,
            "candidates": candidates,
        })
    return {
        "status": "LRKZ_V122_TRAIN_TARGET_AND_VALIDATION_CONTRAST_DIAGNOSTIC",
        "target_rows": target_rows, "validation_rows": rows,
        "scope": "Development-only train centers and original validation inputs; V114 tests were observed before this sweep; no new test queried.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
