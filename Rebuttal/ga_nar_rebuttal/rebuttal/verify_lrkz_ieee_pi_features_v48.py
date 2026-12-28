"""Retrain the eight fixed V48 feature models and replay saved validation predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge

from rebuttal.model import PaperFaithfulGANR


FEATURES = [
    "standardized_q", "true_standardized_z_oracle_only",
    "frozen_predicted_standardized_z",
    "standardized_q_plus_frozen_predicted_z",
]
METHODS = ["ridge_alpha_1", "hist_gradient_boosting_depth_6_iter_200"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_predictions(model: PaperFaithfulGANR, x: np.ndarray) -> np.ndarray:
    parts = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            parts.append(model(torch.from_numpy(x[start:start + 256]).double()).numpy())
    return np.concatenate(parts)


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_pi_feature_study_v48.json"
    summary_path = root / "rebuttal_runs/LRKZ_IEEE_PI_FEATURE_STUDY_V48/summary.json"
    vector_path = summary_path.with_name("predictions.npz")
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_V48_FIXED_IEEE_PI_FEATURE_PREDICTABILITY_DIAGNOSTIC" or
            summary["train_geometry_centers"] != 11264 or
            summary["geometry_validation_centers"] != 256 or
            summary["features"] != FEATURES or summary["methods"] != METHODS or
            len(summary["rows"]) != 8 or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["predictions"] != sha(vector_path) or
            summary["supervised_validation_or_test_inputs_used"] or
            not summary["true_z_oracle_feature_not_deployable"]):
        raise ValueError("V48 source or fixed feature grid invalid")
    dataset_path = root / config["dataset"]
    old_path = root / config["v34_targets"]
    mid_path = root / config["v43_targets"]
    new_path = root / config["v46_targets"]
    checkpoint_path = root / config["frozen_neural_state_predictor"]
    for key, path in (("dataset", dataset_path), ("v34_targets", old_path),
                      ("v43_targets", mid_path), ("v46_targets", new_path),
                      ("frozen_predictor", checkpoint_path)):
        if summary["source_hashes"][key] != sha(path):
            raise ValueError(f"V48 source changed: {key}")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
    with np.load(old_path, allow_pickle=False) as old:
        old_ids, old_pi, projector = (
            old["center_indices"], old["pi"][0], old["projectors"][0])
    with np.load(mid_path, allow_pickle=False) as mid:
        mid_ids, mid_pi = mid["center_indices"], mid["pi"][0]
    with np.load(new_path, allow_pickle=False) as new:
        new_ids, new_pi = new["center_indices"], new["pi"][0]
    train_ids = np.r_[old_ids, mid_ids[:2048], new_ids[:8192]]
    val_ids = new_ids[8192:]
    y_train = np.r_[old_pi[:, 0], mid_pi[:2048, 0], new_pi[:8192, 0]]
    y_val = new_pi[8192:, 0]
    q_train = ((q[train_ids] - q_mean) / q_scale).astype(np.float64)
    q_val = ((q[val_ids] - q_mean) / q_scale).astype(np.float64)
    z_train = ((z[train_ids] - z_mean) / z_scale).astype(np.float64)
    z_val = ((z[val_ids] - z_mean) / z_scale).astype(np.float64)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = PaperFaithfulGANR(q.shape[1], z.shape[1], projector, "relu", adapter_scale=.1)
    model.load_state_dict(payload["state_dict"], strict=True)
    model = model.double().eval()
    torch.set_num_threads(4)
    predicted_train = state_predictions(model, q_train.astype(np.float32))
    predicted_val = state_predictions(model, q_val.astype(np.float32))
    features = {
        FEATURES[0]: (q_train, q_val),
        FEATURES[1]: (z_train, z_val),
        FEATURES[2]: (predicted_train, predicted_val),
        FEATURES[3]: (np.c_[q_train, predicted_train], np.c_[q_val, predicted_val]),
    }
    constant_rmse = math.sqrt(float(np.mean((y_val - y_train.mean()) ** 2)))
    with np.load(vector_path, allow_pickle=False) as saved:
        if (not np.array_equal(saved["geometry_val_indices"], val_ids) or
                not np.allclose(saved["pi_target"], y_val, rtol=0, atol=1e-12) or
                not np.allclose(saved["frozen_predicted_z"], predicted_val, rtol=0, atol=1e-10) or
                abs(float(saved["pi_train_mean"]) - y_train.mean()) > 1e-12):
            raise ValueError("V48 saved geometry target or frozen feature differs")
        rows = []
        recorded = {(row["feature"], row["method"]): row for row in summary["rows"]}
        for feature in FEATURES:
            x_train, x_val = features[feature]
            for method in METHODS:
                estimator = (Ridge(alpha=1.0) if method == METHODS[0] else
                             HistGradientBoostingRegressor(
                                 max_depth=6, max_iter=200, learning_rate=.05,
                                 l2_regularization=.01, random_state=20261148))
                estimator.fit(x_train, y_train)
                prediction = estimator.predict(x_val)
                key = f"{feature}__{method}"
                error = math.sqrt(float(np.mean((prediction - y_val) ** 2)))
                row = recorded[(feature, method)]
                if (not np.allclose(prediction, saved[key], rtol=0, atol=1e-10) or
                        abs(error - row["geometry_val_rmse"]) > 1e-10 or
                        abs(constant_rmse - row["train_mean_constant_rmse"]) > 1e-10 or
                        abs(error / constant_rmse - row["rmse_over_constant"]) > 1e-10):
                    raise ValueError(f"V48 fixed model replay differs: {key}")
                rows.append({"feature": feature, "method": method,
                             "rmse_over_constant": error / constant_rmse})
    if len(rows) != 8:
        raise ValueError("V48 fixed model grid incomplete")
    return {
        "status": "PASS_LRKZ_V48_EIGHT_FIXED_PI_FEATURE_REPLAYS",
        "models": len(rows), "train_centers": 11264, "geometry_val_centers": 256,
        "rows": rows,
        "deployable_frozen_prediction_ridge_ratio": next(
            row["rmse_over_constant"] for row in rows
            if row["feature"] == FEATURES[2] and row["method"] == METHODS[0]),
        "oracle_true_state_not_deployable": True,
        "supervised_validation_or_test_inputs_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "summary": sha(summary_path),
                          "vectors": sha(vector_path), "verification_code": sha(Path(__file__))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"],
                      "deployable_ratio": result["deployable_frozen_prediction_ridge_ratio"]}, indent=2))


if __name__ == "__main__":
    main()
