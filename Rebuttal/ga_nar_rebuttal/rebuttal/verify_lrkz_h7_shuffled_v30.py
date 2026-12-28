"""Verify 21 shuffled-target controls, permutations and original-test vectors."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_h7_shuffled_v30 import load_assets, shuffle_seed


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_h7_shuffled_targets_v30.json"
    config = json.loads(config_path.read_text())
    source = root / "rebuttal_runs/LRKZ_H7_SHUFFLED_TRAIN_V30"
    launch_path = source / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (launch["status"] != "LRKZ_H7_V30_SHUFFLED_MATRIX_PROCESSES_COMPLETE" or
            launch["expected_jobs"] != 21 or launch["passed_processes"] != 21 or
            launch["config_sha256"] != sha(config_path) or
            launch["training_code_sha256"] != sha(root / "rebuttal/run_lrkz_h7_shuffled_v30.py")):
        raise ValueError("V30 shuffled matrix is incomplete")
    torch.set_num_threads(min(torch.get_num_threads(), 8))
    rows = []
    for system, activations in config["systems"].items():
        for activation in activations:
            for seed in config["seeds"]:
                folder = source / system / activation / "targets_shuffled" / str(seed)
                metrics_path, checkpoint_path, vector_path = (folder / name for name in
                    ("metrics.json", "checkpoint.pt", "predictions_test.npz"))
                metrics = json.loads(metrics_path.read_text())
                arrays, dataset_path, centers, center_ids, rho, pi, projector, target_sources = load_assets(
                    workspace, root, config, system, "physics_true", seed)
                permutation = np.random.default_rng(shuffle_seed(config["protocol_id"], system, seed)).permutation(len(center_ids))
                permutation_hash = hashlib.sha256(np.ascontiguousarray(permutation).view(np.uint8)).hexdigest()
                if (metrics["status"] != "V30_REVISED_ACTIVE_GANR_SHUFFLED_TARGETS_EXPLORATORY_GATE_UNCERTIFIED" or
                        metrics["system"] != system or metrics["activation"] != activation or
                        metrics["variant"] != "targets_shuffled" or metrics["seed"] != seed or
                        metrics["target_shuffle_seed"] != shuffle_seed(config["protocol_id"], system, seed) or
                        metrics["target_permutation_sha256"] != permutation_hash or
                        metrics["source_hashes"]["protocol"] != sha(config_path) or
                        metrics["source_hashes"]["dataset"] != sha(dataset_path) or
                        metrics["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metrics["source_hashes"]["vectors"] != sha(vector_path) or
                        metrics["source_hashes"]["training_code"] != sha(root / "rebuttal/run_lrkz_h7_shuffled_v30.py") or
                        metrics["test_used_for_selection"] or metrics["appendix_j_certified"] or
                        metrics["paper_faithful_submitted_claim"] or
                        not all(value > 0 for value in metrics["first_gradient_norms"].values())):
                    raise ValueError(f"V30 run lost source binding: {folder}")
                for key, expected in target_sources.items():
                    if metrics["source_hashes"].get(key) != expected:
                        raise ValueError("V30 train-only geometry target bank changed")
                test = arrays["test"].astype(int)
                target = ((arrays["z"][test] - arrays["z_mean"]) /
                          arrays["z_scale"]).astype(np.float32)
                with np.load(vector_path, allow_pickle=False) as saved:
                    if not np.array_equal(saved["test_index"], test):
                        raise ValueError("V30 saved test IDs changed")
                    prediction, physical, saved_residual = (saved[key] for key in
                        ("prediction_std", "physical_prediction", "physical_residuals"))
                mse = float(np.mean((prediction - target) ** 2))
                physical_system = make_system(system)
                residual = np.asarray([
                    np.linalg.norm(physical_system.residual(state, parameter)) /
                    math.sqrt(physical_system.state_dimension)
                    for state, parameter in zip(physical, arrays["q"][test])])
                if (abs(mse - metrics["mse_std"]) > 1e-10 or
                        abs(float(residual.mean()) - metrics["residual_mean"]) > 1e-10 or
                        not np.allclose(residual, saved_residual, atol=1e-10, rtol=0)):
                    raise ValueError("V30 saved prediction or residual metric changed")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(centers.shape[1], target.shape[1], projector,
                                          activation, adapter_scale=config["training"]["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                x = ((arrays["q"][test[:32]] - arrays["q_mean"]) /
                     arrays["q_scale"]).astype(np.float32)
                with torch.no_grad():
                    replay = model(torch.from_numpy(x).double()).numpy()
                if not np.allclose(replay, prediction[:32], atol=1e-10, rtol=0):
                    raise ValueError("V30 frozen checkpoint output differs")
                rows.append({"system": system, "activation": activation,
                             "seed": seed, "mse_std": mse,
                             "residual_mean": float(residual.mean()),
                             "permutation_sha256": permutation_hash,
                             "checkpoint_sha256": sha(checkpoint_path),
                             "vectors_sha256": sha(vector_path)})
    if len(rows) != 21 or len({(r["system"], r["activation"], r["seed"]) for r in rows}) != 21:
        raise ValueError("V30 verifier did not cover all 21 jobs")
    return {"status": "PASS_LRKZ_H7_V30_21_SHUFFLED_TARGET_RUNS",
            "runs": len(rows), "settings": 7, "rows": rows,
            "joint_train_target_permutation_verified": True,
            "test_used_for_selection": False, "appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "launch": sha(launch_path),
                              "verification_code": sha(Path(__file__))},
            "scope": "All seven settings and seeds 0/1/2 use the same active architecture as V23. Only frozen training-center rho/pi pairs are jointly permuted; original-test predictions and physical residuals are independently replayed. A new V31 holdout is still required for confirmation."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "runs": report["runs"]}, indent=2))


if __name__ == "__main__":
    main()
