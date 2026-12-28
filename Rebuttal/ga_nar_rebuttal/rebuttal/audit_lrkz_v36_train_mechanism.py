"""Pair frozen V36 train-center modulation with the V34 mechanism audit."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, VARIANTS, BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.sqrt(np.mean((prediction - target) ** 2)))


def audit(root: Path) -> dict:
    verification_path = root / "audits/lrkz_ieee_modulation_v36_training_verification.json"
    prior_path = root / "audits/lrkz_v34_train_mechanism.json"
    verification, prior = (json.loads(path.read_text()) for path in
                           (verification_path, prior_path))
    if (verification["status"] != "PASS_LRKZ_V36_54_ACTIVE_IEEE_SCALE_POINT_ONE_CHECKPOINTS" or
            verification["jobs"] != 54 or verification["test_used_for_training_or_selection"] or
            prior["status"] != "PASS_LRKZ_V34_FROZEN_TRAIN_CENTER_MECHANISM_DIAGNOSTIC" or
            prior["models"] != 54):
        raise ValueError("V36 or V34 model cohort not independently verified")
    config_path = root / "configs/lrkz_ieee_modulation_scale_v36.json"
    config = json.loads(config_path.read_text())
    dataset_path = root / config["dataset"]
    target_path = root / config["source_targets"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        q = data["q"]
        output_dim = data["z"].shape[1]
    with np.load(target_path, allow_pickle=False) as targets:
        centers, indices, rho = (targets[key] for key in
                                 ("centers", "center_indices", "rho"))
        pi_bank, projectors = targets["pi"], targets["projectors"]
    if not np.array_equal(centers, q[indices]):
        raise ValueError("V36 train centers changed")
    x = ((centers - q_mean) / q_scale).astype(np.float32)
    model_root = root / "rebuttal_runs/LRKZ_IEEE_MODULATION_TRAIN_V36"
    prior_rows = {(row["activation"], row["variant"], row["seed"]): row for row in prior["rows"]}
    torch.set_num_threads(4)
    rows = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in config["seeds"]:
                key = (activation, variant, seed)
                index = seed + 1 if variant == "projector_random" else 0
                pi_target = (np.full((len(x), 2), .5)
                             if variant == "allocation_uniform" else pi_bank[index])
                folder = model_root / activation / variant / str(seed)
                checkpoint_path = folder / "checkpoint.pt"
                metric = json.loads((folder / "metrics.json").read_text())
                if (metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric["source_hashes"]["targets"] != sha(target_path)):
                    raise ValueError(f"V36 frozen model changed: {folder}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x.shape[1], output_dim, projectors[index],
                                          activation, adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                rho_hat, pi_hat = [], []
                mod_sq = np.zeros(4, dtype=np.float64)
                gate_sq = np.zeros(4, dtype=np.float64)
                with torch.no_grad():
                    for start in range(0, len(x), 128):
                        _, aux = model(torch.from_numpy(x[start:start + 128]).double(),
                                       return_aux=True, return_diagnostics=True)
                        rho_hat.append(aux["rho"].numpy())
                        pi_hat.append(aux["pi"].numpy())
                        for layer, item in enumerate(model.last_diagnostics):
                            mod_sq[layer] += float(item["modulation"].square().sum())
                            gate_sq[layer] += float(item["base_gate"].square().sum())
                rho_pred = np.concatenate(rho_hat)
                pi_pred = np.concatenate(pi_hat)
                rho_const = rmse(np.full_like(rho, rho.mean()), rho)
                pi_const = rmse(np.broadcast_to(pi_target.mean(axis=0), pi_target.shape), pi_target)
                ratios = np.sqrt(mod_sq / gate_sq).tolist()
                prior_mean = statistics.mean(prior_rows[key]["layer_modulation_to_base_rms"])
                rows.append({
                    "activation": activation, "variant": variant, "seed": seed,
                    "rho_fit_ratio": rmse(rho_pred, rho) / rho_const,
                    "pi_fit_ratio": (rmse(pi_pred, pi_target) / pi_const if pi_const > 1e-12 else None),
                    "layer_modulation_to_base_rms": ratios,
                    "mean_modulation_to_base_rms": statistics.mean(ratios),
                    "v34_mean_modulation_to_base_rms": prior_mean,
                    "v36_over_v34_modulation_ratio": statistics.mean(ratios) / prior_mean,
                    "checkpoint_sha256": sha(checkpoint_path),
                })
    if len(rows) != 54:
        raise ValueError("V36 train-center mechanism rows incomplete")
    by_variant = {}
    for variant in VARIANTS:
        part = [row for row in rows if row["variant"] == variant]
        by_variant[variant] = {
            "runs": len(part),
            "rho_fit_ratio_mean": statistics.mean(row["rho_fit_ratio"] for row in part),
            "pi_fit_ratio_mean": (statistics.mean(row["pi_fit_ratio"] for row in part)
                                  if variant != "allocation_uniform" else None),
            "modulation_to_base_rms_mean": statistics.mean(row["mean_modulation_to_base_rms"] for row in part),
            "v36_over_v34_modulation_ratio_mean": statistics.mean(row["v36_over_v34_modulation_ratio"] for row in part),
        }
    return {"status": "PASS_LRKZ_V36_FROZEN_TRAIN_CENTER_SCALE_MECHANISM_DIAGNOSTIC",
            "models": len(rows), "centers": len(x),
            "external_holdout_or_test_used": False,
            "rows": rows, "by_variant": by_variant,
            "source_hashes": {"training_verification": sha(verification_path),
                              "prior_mechanism": sha(prior_path),
                              "config": sha(config_path), "dataset": sha(dataset_path),
                              "targets": sha(target_path), "code": sha(Path(__file__))},
            "claim_boundary": "Train-center information uptake and modulation strength only. External performance must be measured on V37; V34 and V36 use different training protocols."}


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
