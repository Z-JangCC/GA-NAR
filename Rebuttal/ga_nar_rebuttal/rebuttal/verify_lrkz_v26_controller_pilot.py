"""Verify six frozen controller-only checkpoints on geometry validation rows."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.train_lrkz_v26_controller_pilot import heads


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_v26_controller_pilot.json"
    config = json.loads(config_path.read_text())
    training_code = root / "rebuttal/train_lrkz_v26_controller_pilot.py"
    rows = []
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    for system in config["systems"]:
        release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store"
        dataset_path = release / "processed" / system / "dataset.npz"
        old_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
        expanded_path = root / "rebuttal_runs/LRKZ_GEOMETRY_EXPANSION_V26" / system / "targets.npz"
        with np.load(dataset_path, allow_pickle=False) as dataset:
            q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
            output_dim = dataset["z"].shape[1]
        with np.load(old_path, allow_pickle=False) as old, np.load(expanded_path, allow_pickle=False) as new:
            physical_projector = old["projectors"][0]
            train_rho = np.concatenate((old["rho"], new["rho"][:1792]))
            train_pi = np.concatenate((old["pi"][0], new["pi"][:1792]))
            centers, target_rho, target_pi = new["centers"][1792:], new["rho"][1792:], new["pi"][1792:]
        x = ((centers - q_mean) / q_scale).astype(np.float32)
        rho_baseline = float(np.mean((train_rho.mean() - target_rho) ** 2))
        pi_mean = train_pi.mean(axis=0)
        pi_baseline = float(.5 * np.mean(np.sum((np.sqrt(pi_mean) - np.sqrt(target_pi)) ** 2, axis=1)))
        for seed in config["seeds"]:
            folder = root / "rebuttal_runs/LRKZ_V26_CONTROLLER_PILOT" / system / str(seed)
            metrics_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["status"] != "LRKZ_V26_CONTROLLER_TRAIN_VALIDATION_ONLY" or
                    metrics["seed"] != seed or metrics["system"] != system or
                    metrics["source_hashes"]["config"] != sha(config_path) or
                    metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                    metrics["source_hashes"]["old_targets"] != sha(old_path) or
                    metrics["source_hashes"]["new_targets"] != sha(expanded_path) or
                    metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                    metrics["source_hashes"]["code"] != sha(training_code) or
                    metrics["external_test_used_for_training_or_selection"] or
                    metrics["prediction_backbone_trained"] or metrics["appendix_j_certified"]):
                raise ValueError(f"V26 controller source mismatch: {folder}")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = PaperFaithfulGANR(x.shape[1], output_dim, physical_projector,
                                      config["activation"], adapter_scale=config["adapter_scale"])
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            with torch.no_grad():
                rho_hat, pi_hat = heads(model, torch.from_numpy(x).double())
            rho_hat, pi_hat = rho_hat.numpy(), pi_hat.numpy()
            rho_mse = float(np.mean((rho_hat - target_rho) ** 2))
            pi_hellinger = float(.5 * np.mean(np.sum((np.sqrt(pi_hat) - np.sqrt(target_pi)) ** 2, axis=1)))
            if (abs(rho_mse - metrics["geometry_val_rho_mse"]) > 1e-10 or
                    abs(pi_hellinger - metrics["geometry_val_pi_hellinger"]) > 1e-10 or
                    abs(rho_baseline - metrics["geometry_val_rho_constant_baseline_mse"]) > 1e-10 or
                    abs(pi_baseline - metrics["geometry_val_pi_constant_baseline_hellinger"]) > 1e-10):
                raise ValueError(f"V26 controller validation replay differs: {folder}")
            rows.append({"system": system, "seed": seed,
                         "rho_ratio_to_constant": rho_mse / rho_baseline,
                         "pi_ratio_to_constant": pi_hellinger / pi_baseline,
                         "best_epoch": metrics["best_epoch"],
                         "checkpoint_sha256": sha(checkpoint_path),
                         "metrics_sha256": sha(metrics_path)})
    if len(rows) != 6:
        raise ValueError("V26 controller pilot is incomplete")
    return {"status": "PASS_LRKZ_V26_SIX_CONTROLLER_VALIDATION_REPLAYS",
            "models": len(rows), "rows": rows,
            "all_rho_better_than_constant": all(row["rho_ratio_to_constant"] < 1 for row in rows),
            "all_pi_better_than_constant": all(row["pi_ratio_to_constant"] < 1 for row in rows),
            "external_test_used_for_selection": False,
            "appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "training_code": sha(training_code),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "models": report["models"],
                      "all_rho_better_than_constant": report["all_rho_better_than_constant"],
                      "all_pi_better_than_constant": report["all_pi_better_than_constant"]}, indent=2))


if __name__ == "__main__":
    main()
