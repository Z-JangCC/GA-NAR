"""Fixed-model train-only predictability diagnostic for expanded IEEE pi."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path) -> dict:
    verification_path = root / "audits/lrkz_ieee_geometry_expansion_v43_verification.json"
    verified = json.loads(verification_path.read_text())
    if (verified["status"] != "PASS_LRKZ_V43_EXPANDED_TRAIN_ONLY_GEOMETRY_TARGETS" or
            verified["combined_train_centers"] != 3072 or
            verified["geometry_validation_centers"] != 256):
        raise ValueError("V43 target split is not verified")
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    old_path = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz"
    new_path = root / "rebuttal_runs/LRKZ_IEEE_GEOMETRY_EXPANSION_V43/targets.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
    with np.load(old_path, allow_pickle=False) as old:
        old_indices, old_pi = old["center_indices"], old["pi"]
    with np.load(new_path, allow_pickle=False) as new:
        new_indices, new_pi = new["center_indices"], new["pi"]
    train_indices = np.r_[old_indices, new_indices[:2048]]
    val_indices = new_indices[2048:]
    x_train = ((q[train_indices] - q_mean) / q_scale).astype(np.float64)
    x_val = ((q[val_indices] - q_mean) / q_scale).astype(np.float64)
    if len(x_train) != 3072 or len(x_val) != 256:
        raise ValueError("V43 predictor train/validation sizes differ")
    methods = {
        "ridge_alpha_1": lambda: Ridge(alpha=1.0),
        "rbf_kernel_ridge_alpha_1e-3_gamma_1_over_d":
            lambda: KernelRidge(alpha=.001, kernel="rbf", gamma=1 / x_train.shape[1]),
        "hist_gradient_boosting_depth_6_iter_200":
            lambda: HistGradientBoostingRegressor(
                max_depth=6, max_iter=200, learning_rate=.05,
                l2_regularization=.01, random_state=20261143),
        "knn_8_distance": lambda: KNeighborsRegressor(n_neighbors=8, weights="distance"),
    }
    rows = []
    for projector in range(4):
        y_train = np.r_[old_pi[projector, :, 0], new_pi[projector, :2048, 0]]
        y_val = new_pi[projector, 2048:, 0]
        constant_rmse = math.sqrt(float(np.mean((y_val - y_train.mean()) ** 2)))
        if constant_rmse <= 0:
            raise ValueError("V43 pi constant baseline has zero error")
        for name, make_model in methods.items():
            model = make_model()
            model.fit(x_train, y_train)
            prediction = model.predict(x_val)
            rmse = math.sqrt(float(np.mean((prediction - y_val) ** 2)))
            rows.append({
                "projector": "physical" if projector == 0 else f"random_{projector - 1}",
                "method": name,
                "val_rmse": rmse,
                "train_mean_constant_rmse": constant_rmse,
                "rmse_over_constant": rmse / constant_rmse,
                "validation_predicted_pi_sd": float(np.std(prediction, ddof=1)),
                "validation_target_pi_sd": float(np.std(y_val, ddof=1)),
            })
    if len(rows) != 16:
        raise ValueError("fixed V43 pi predictability grid incomplete")
    return {
        "status": "LRKZ_V43_FIXED_MODEL_PI_PREDICTABILITY_DIAGNOSTIC",
        "train_centers": len(x_train),
        "geometry_validation_centers": len(x_val),
        "methods": list(methods),
        "projectors": 4,
        "rows": rows,
        "training_or_supervised_test_access": False,
        "model_choice_after_validation": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "verification": sha(verification_path), "dataset": sha(dataset_path),
            "old_targets": sha(old_path), "new_targets": sha(new_path),
            "code": sha(Path(__file__)),
        },
        "claim_boundary": "Fixed classical model diagnostics on the V43 geometry-validation partition. This tests whether pi is predictable from q under several established mappings; no final GANR model or independent solver test endpoint is evaluated.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "rows": result["rows"]}, indent=2))


if __name__ == "__main__":
    main()
