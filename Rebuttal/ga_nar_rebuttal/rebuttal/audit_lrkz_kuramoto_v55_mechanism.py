"""Audit V55 train-center controller fit and realized modulation."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.build_lrkz_kuramoto_revised_targets_v53 import sha
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_kuramoto_stronger_v55 import ACTIVATIONS, VARIANTS, BUDGET


def audit(workspace: Path, root: Path) -> dict:
    verification_path = root / "audits/lrkz_kuramoto_stronger_v55_training_verification.json"
    verified = json.loads(verification_path.read_text())
    if (verified["status"] != "PASS_LRKZ_V55_54_STRONGER_ACTIVE_KURAMOTO_CHECKPOINTS" or
            verified["jobs"] != 54 or verified["test_used_for_training_or_selection"]):
        raise ValueError("V55 models not frozen and verified")
    config_path = root / "configs/lrkz_kuramoto_stronger_active_v55.json"
    config = json.loads(config_path.read_text())
    dataset_path = (workspace / config["source_release"] / "data_store/processed" /
                    "kuramoto64/dataset.npz")
    target_path = root / config["source_targets"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale = (data[key] for key in ("q", "q_mean", "q_scale"))
    with np.load(target_path, allow_pickle=False) as bank:
        indices, centers, rho, pi, projectors = (bank[key] for key in
            ("center_indices", "centers", "rho", "pi", "projectors"))
    if not np.array_equal(centers, q[indices]):
        raise ValueError("V55 target provenance changed")
    x = ((centers - q_mean) / q_scale).astype(np.float32)
    model_root = root / "rebuttal_runs/LRKZ_KURAMOTO_STRONGER_TRAIN_V55"
    torch.set_num_threads(4)
    rows = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in config["seeds"]:
                index = seed + 1 if variant == "projector_random" else 0
                pi_target = (np.full((len(x), 2), .5) if variant == "allocation_uniform"
                             else pi[index])
                folder = model_root / activation / variant / str(seed)
                checkpoint_path, metric_path = folder / "checkpoint.pt", folder / "metrics.json"
                metric = json.loads(metric_path.read_text())
                if (metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric["source_hashes"]["targets"] != sha(target_path)):
                    raise ValueError("V55 frozen model or targets changed")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(63, 63, projectors[index], activation,
                                          adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                rho_pred, pi_pred = [], []
                mod_sq, gate_sq = np.zeros(4), np.zeros(4)
                with torch.no_grad():
                    for start in range(0, len(x), 128):
                        _, aux = model(torch.from_numpy(x[start:start + 128]).double(),
                                       return_aux=True, return_diagnostics=True)
                        rho_pred.append(aux["rho"].numpy())
                        pi_pred.append(aux["pi"].numpy())
                        for layer, diagnostic in enumerate(model.last_diagnostics):
                            mod_sq[layer] += float(diagnostic["modulation"].square().sum())
                            gate_sq[layer] += float(diagnostic["base_gate"].square().sum())
                rho_hat, pi_hat = np.concatenate(rho_pred), np.concatenate(pi_pred)
                rho_const = np.sqrt(np.mean((rho - rho.mean()) ** 2))
                pi_const = np.sqrt(np.mean((pi_target - pi_target.mean(0)) ** 2))
                rows.append({"activation": activation, "variant": variant, "seed": seed,
                             "best_epoch": metric["best_epoch"],
                             "best_val_prediction_mse": metric["best_val_prediction_mse"],
                             "rho_fit_ratio": float(np.sqrt(np.mean((rho_hat-rho)**2)) / rho_const),
                             "pi_fit_ratio": (float(np.sqrt(np.mean((pi_hat-pi_target)**2)) / pi_const)
                                              if pi_const > 1e-12 else None),
                             "pi_prediction_dominant_sd": float(pi_hat[:,0].std(ddof=1)),
                             "pi_target_dominant_sd": float(pi_target[:,0].std(ddof=1)),
                             "modulation_to_base_rms": float(np.sqrt(mod_sq.sum()/gate_sq.sum())),
                             "checkpoint_sha256": sha(checkpoint_path)})
    by_variant = {}
    for variant in VARIANTS:
        part = [row for row in rows if row["variant"] == variant]
        by_variant[variant] = {
            "runs": len(part),
            "best_epoch_lt_50": sum(row["best_epoch"] < 50 for row in part),
            "best_epoch_ge_300": sum(row["best_epoch"] >= 300 for row in part),
            "mean_val_prediction_mse": statistics.mean(row["best_val_prediction_mse"] for row in part),
            "rho_fit_ratio_mean": statistics.mean(row["rho_fit_ratio"] for row in part),
            "pi_fit_ratio_mean": (statistics.mean(row["pi_fit_ratio"] for row in part)
                                  if variant != "allocation_uniform" else None),
            "pi_prediction_dominant_sd_mean": statistics.mean(
                row["pi_prediction_dominant_sd"] for row in part),
            "modulation_to_base_rms_mean": statistics.mean(row["modulation_to_base_rms"] for row in part),
        }
    return {"status": "LRKZ_V55_KURAMOTO_FROZEN_TRAIN_CENTER_MECHANISM_AUDIT",
            "models": len(rows), "centers": len(x),
            "external_holdout_or_test_used": False,
            "rows": rows, "by_variant": by_variant,
            "source_hashes": {"training_verification": sha(verification_path),
                              "config": sha(config_path), "dataset": sha(dataset_path),
                              "targets": sha(target_path), "code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "by_variant": result["by_variant"]},
                     indent=2))


if __name__ == "__main__":
    main()
