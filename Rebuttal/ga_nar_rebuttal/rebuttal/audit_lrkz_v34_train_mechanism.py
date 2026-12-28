"""Train-center controller fit and layer modulation for the frozen V34 models."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_ieee_revised_v34 import ACTIVATIONS, VARIANTS


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((prediction - target) ** 2)))


def audit(root: Path) -> dict:
    verification_path = root / "audits/lrkz_ieee_revised_v34_training_verification.json"
    verification = json.loads(verification_path.read_text())
    if (verification["status"] != "PASS_LRKZ_V34_54_ACTIVE_REVISED_GATE_IEEE_CHECKPOINTS" or
            verification["jobs"] != 54 or verification["test_used_for_training_or_selection"]):
        raise ValueError("V34 54-model source is not frozen and verified")
    config_path = root / "configs/lrkz_ieee_revised_gate_v34.json"
    config = json.loads(config_path.read_text())
    dataset_path = root / config["dataset"]
    target_path = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        q = data["q"]
        output_dim = data["z"].shape[1]
    with np.load(target_path, allow_pickle=False) as targets:
        centers, indices, rho = (targets[key] for key in ("centers", "center_indices", "rho"))
        pi_bank, projectors = targets["pi"], targets["projectors"]
    if not np.array_equal(centers, q[indices]):
        raise ValueError("V34 train centers changed")
    x = ((centers - q_mean) / q_scale).astype(np.float32)
    model_root = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TRAIN_V34"
    torch.set_num_threads(4)
    rows = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in config["seeds"]:
                index = seed + 1 if variant == "projector_random" else 0
                pi_target = (np.full((len(x), 2), .5)
                             if variant == "allocation_uniform" else pi_bank[index])
                folder = model_root / activation / variant / str(seed)
                checkpoint_path = folder / "checkpoint.pt"
                metrics_path = folder / "metrics.json"
                metrics = json.loads(metrics_path.read_text())
                if (metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metrics["source_hashes"]["targets"] != sha(target_path)):
                    raise ValueError(f"V34 frozen model or targets changed: {folder}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x.shape[1], output_dim,
                                          projectors[index], activation,
                                          adapter_scale=config["training"]["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                rho_pred, pi_pred = [], []
                mod_sq = np.zeros(4, dtype=np.float64)
                gate_sq = np.zeros(4, dtype=np.float64)
                with torch.no_grad():
                    for start in range(0, len(x), 128):
                        _, aux = model(torch.from_numpy(x[start:start + 128]).double(),
                                       return_aux=True, return_diagnostics=True)
                        rho_pred.append(aux["rho"].numpy())
                        pi_pred.append(aux["pi"].numpy())
                        for layer, diagnostic in enumerate(model.last_diagnostics):
                            mod_sq[layer] += float(diagnostic["modulation"].square().sum())
                            gate_sq[layer] += float(diagnostic["base_gate"].square().sum())
                rho_hat = np.concatenate(rho_pred)
                pi_hat = np.concatenate(pi_pred)
                rho_constant = rmse(np.full_like(rho, rho.mean()), rho)
                pi_constant = rmse(np.broadcast_to(pi_target.mean(axis=0), pi_target.shape), pi_target)
                rows.append({
                    "activation": activation, "variant": variant, "seed": seed,
                    "rho_rmse": rmse(rho_hat, rho),
                    "rho_constant_rmse": rho_constant,
                    "rho_fit_ratio": rmse(rho_hat, rho) / rho_constant,
                    "rho_prediction_sd": float(rho_hat.std(ddof=1)),
                    "rho_target_sd": float(rho.std(ddof=1)),
                    "pi_rmse": rmse(pi_hat, pi_target),
                    "pi_constant_rmse": pi_constant,
                    "pi_fit_ratio": (rmse(pi_hat, pi_target) / pi_constant
                                     if pi_constant > 1e-12 else None),
                    "pi_prediction_dominant_sd": float(pi_hat[:, 0].std(ddof=1)),
                    "pi_target_dominant_sd": float(pi_target[:, 0].std(ddof=1)),
                    "layer_modulation_to_base_rms": np.sqrt(mod_sq / gate_sq).tolist(),
                    "checkpoint_sha256": sha(checkpoint_path),
                })
    if len(rows) != 54:
        raise ValueError("V34 mechanism audit missing model rows")
    by_variant = {}
    for variant in VARIANTS:
        part = [row for row in rows if row["variant"] == variant]
        by_variant[variant] = {
            "runs": len(part),
            "rho_fit_ratio_mean": statistics.mean(row["rho_fit_ratio"] for row in part),
            "pi_fit_ratio_mean": (statistics.mean(row["pi_fit_ratio"] for row in part)
                                  if variant != "allocation_uniform" else None),
            "modulation_to_base_rms_mean": statistics.mean(
                statistics.mean(row["layer_modulation_to_base_rms"]) for row in part),
        }
    return {
        "status": "PASS_LRKZ_V34_FROZEN_TRAIN_CENTER_MECHANISM_DIAGNOSTIC",
        "models": len(rows), "centers": len(x),
        "external_holdout_or_test_used": False,
        "rows": rows, "by_variant": by_variant,
        "source_hashes": {"training_verification": sha(verification_path),
                          "config": sha(config_path), "dataset": sha(dataset_path),
                          "targets": sha(target_path), "code": sha(Path(__file__))},
        "claim_boundary": "Train-center target fit and modulation magnitude are diagnostics of information uptake, not external performance or revised-gate certification."
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "by_variant": result["by_variant"]}, indent=2))


if __name__ == "__main__":
    main()
