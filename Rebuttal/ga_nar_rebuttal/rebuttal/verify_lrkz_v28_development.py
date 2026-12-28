"""Verify all twelve V28 train/validation-only checkpoints and data binding."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_v28_end_to_end_physics_pilot.json"
    config = json.loads(config_path.read_text())
    source = root / "rebuttal_runs/LRKZ_V28_END_TO_END_PHYSICS_PILOT"
    launch_path = source / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (launch["status"] != "LRKZ_V28_PHYSICS_ONLY_DEVELOPMENT_MATRIX_COMPLETE" or
            launch["jobs_expected"] != 12 or launch["jobs_passed"] != 12 or
            launch["config_sha256"] != sha(config_path) or
            launch["training_code_sha256"] != sha(root / "rebuttal/run_lrkz_v28_end_to_end_physics_pilot.py") or
            launch["test_evaluation_started"] or launch["causal_attribution_claim_allowed"]):
        raise ValueError("V28 development launch incomplete")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for system, activations in config["systems"].items():
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        with np.load(dataset_path, allow_pickle=False) as data:
            val = data["val"].astype(int)
            x_val = ((data["q"][val] - data["q_mean"]) / data["q_scale"]).astype(np.float32)
            y_val = ((data["z"][val] - data["z_mean"]) / data["z_scale"]).astype(np.float32)
        old_target_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
        new_target_path = root / "rebuttal_runs/LRKZ_GEOMETRY_EXPANSION_V26" / system / "targets.npz"
        with np.load(old_target_path, allow_pickle=False) as old:
            projector = old["projectors"][0]
        for activation in activations:
            for seed in config["seeds"]:
                folder = source / system / activation / str(seed)
                metrics_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                metrics = json.loads(metrics_path.read_text())
                controller_path = root / "rebuttal_runs/LRKZ_V26_CONTROLLER_PILOT" / system / str(seed) / "checkpoint.pt"
                if (metrics["status"] != "LRKZ_V28_END_TO_END_PHYSICS_PILOT_TRAIN_VALIDATION_ONLY" or
                        metrics["system"] != system or metrics["activation"] != activation or metrics["seed"] != seed or
                        metrics["source_hashes"]["config"] != sha(config_path) or
                        metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                        metrics["source_hashes"]["old_targets"] != sha(old_target_path) or
                        metrics["source_hashes"]["new_targets"] != sha(new_target_path) or
                        metrics["source_hashes"]["controller_checkpoint"] != sha(controller_path) or
                        metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metrics["source_hashes"]["training_code"] != sha(root / "rebuttal/run_lrkz_v28_end_to_end_physics_pilot.py") or
                        metrics["test_used_for_selection_or_training"] or metrics["appendix_j_certified"] or
                        metrics["causal_attribution_claim_allowed"] or
                        metrics["geometry_train_count"] != 2304 or
                        not all(value > 0 for value in metrics["first_gradient_norms"].values())):
                    raise ValueError(f"V28 job lost protocol binding: {folder}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x_val.shape[1], y_val.shape[1], projector,
                                          activation, adapter_scale=config["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.float().eval()
                with torch.no_grad():
                    prediction = model(torch.from_numpy(x_val)).numpy()
                mse = float(np.mean((prediction - y_val) ** 2))
                if not np.isclose(mse, metrics["best_val_prediction_mse"], rtol=1e-4, atol=1e-8):
                    raise ValueError(f"V28 validation checkpoint replay differs: {folder}")
                previous_metrics_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TRAIN_V23" / system / activation / "physics_true" / str(seed) / "metrics.json"
                previous = json.loads(previous_metrics_path.read_text())
                rows.append({"system": system, "activation": activation, "seed": seed,
                             "validation_mse_v28": mse, "validation_mse_v23": previous["best_val"],
                             "v28_minus_v23_validation_mse": mse - previous["best_val"],
                             "checkpoint_sha256": sha(checkpoint_path),
                             "metrics_sha256": sha(metrics_path)})
    if len(rows) != 12:
        raise ValueError("V28 verifier did not cover all twelve jobs")
    return {"status": "PASS_LRKZ_V28_TWELVE_VALIDATION_ONLY_RUNS",
            "jobs": len(rows), "rows": rows,
            "validation_mse_v28_better_count": sum(row["v28_minus_v23_validation_mse"] < 0 for row in rows),
            "test_evaluation_started": False,
            "causal_attribution_claim_allowed": False,
            "appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "launch": sha(launch_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in
                      ("status", "jobs", "validation_mse_v28_better_count")}, indent=2))


if __name__ == "__main__":
    main()
