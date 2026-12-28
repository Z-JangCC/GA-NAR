"""Fixed feature/model comparison for IEEE physical pi target predictability."""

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


def predict_state(model: PaperFaithfulGANR, x: np.ndarray) -> np.ndarray:
    parts = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            parts.append(model(torch.from_numpy(x[start:start + 256]).double()).numpy())
    return np.concatenate(parts)


def audit(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_PHYSICAL_PI_INPUT_REPRESENTATION_V48" or
            config["status"] != "LOCKED_BEFORE_V48_FEATURE_RESULTS" or
            config["features"] != FEATURES or config["methods"] != METHODS or
            config["train_geometry_centers"] != 11264 or
            config["geometry_validation_centers"] != 256 or
            config["hist_gradient_boosting_random_seed"] != 20261148 or
            config["hist_gradient_boosting_learning_rate"] != .05 or
            config["hist_gradient_boosting_l2"] != .01 or
            config["method_or_feature_selection_on_supervised_test"] or
            config["true_z_allowed_at_inference"] or
            not config["new_external_geometry_confirmation_required"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V48 feature-study protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V48 study output exists: {output}")
    verification_path = root / config["v46_target_verification"]
    verified = json.loads(verification_path.read_text())
    v46_path = root / config["v46_targets"]
    if (verified["status"] != "PASS_LRKZ_V46_11264_TRAIN_ONLY_GEOMETRY_BUDGET" or
            verified["source_hashes"]["targets"] != sha(v46_path)):
        raise ValueError("V48 source geometry not verified")
    dataset_path = root / config["dataset"]
    v34_path = root / config["v34_targets"]
    v43_path = root / config["v43_targets"]
    checkpoint_path = root / config["frozen_neural_state_predictor"]
    metric_path = root / config["frozen_neural_state_predictor_metric"]
    metric = json.loads(metric_path.read_text())
    if (metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
            metric["test_used_for_selection_or_training"]):
        raise ValueError("V48 frozen neural state predictor changed")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_mean, q_scale, z_mean, z_scale = (
            data["q_mean"], data["q_scale"], data["z_mean"], data["z_scale"])
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    with np.load(v34_path, allow_pickle=False) as old:
        old_ids, old_pi, projector = (
            old["center_indices"], old["pi"][0], old["projectors"][0])
    with np.load(v43_path, allow_pickle=False) as mid:
        mid_ids, mid_pi = mid["center_indices"], mid["pi"][0]
    with np.load(v46_path, allow_pickle=False) as new:
        new_ids, new_pi = new["center_indices"], new["pi"][0]
    train_ids = np.r_[old_ids, mid_ids[:2048], new_ids[:8192]]
    geometry_val_ids = new_ids[8192:]
    if (len(train_ids) != 11264 or len(geometry_val_ids) != 256 or
            not np.isin(np.r_[train_ids, geometry_val_ids], train).all() or
            np.intersect1d(np.r_[train_ids, geometry_val_ids], val).size or
            np.intersect1d(np.r_[train_ids, geometry_val_ids], test).size):
        raise ValueError("V48 geometry split invalid")
    target_train = np.r_[old_pi[:, 0], mid_pi[:2048, 0], new_pi[:8192, 0]]
    target_val = new_pi[8192:, 0]
    q_train = ((q[train_ids] - q_mean) / q_scale).astype(np.float64)
    q_val = ((q[geometry_val_ids] - q_mean) / q_scale).astype(np.float64)
    z_train = ((z[train_ids] - z_mean) / z_scale).astype(np.float64)
    z_val = ((z[geometry_val_ids] - z_mean) / z_scale).astype(np.float64)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = PaperFaithfulGANR(q.shape[1], z.shape[1], projector, "relu", adapter_scale=.1)
    model.load_state_dict(payload["state_dict"], strict=True)
    model = model.double().eval()
    torch.set_num_threads(4)
    frozen_train = predict_state(model, q_train.astype(np.float32))
    frozen_val = predict_state(model, q_val.astype(np.float32))
    feature_pairs = {
        FEATURES[0]: (q_train, q_val),
        FEATURES[1]: (z_train, z_val),
        FEATURES[2]: (frozen_train, frozen_val),
        FEATURES[3]: (np.c_[q_train, frozen_train], np.c_[q_val, frozen_val]),
    }
    baseline_rmse = math.sqrt(float(np.mean((target_val - target_train.mean()) ** 2)))
    if baseline_rmse <= 0:
        raise ValueError("V48 physical pi constant baseline undefined")
    rows = []
    predictions = {}
    for feature_name in FEATURES:
        x_train, x_val = feature_pairs[feature_name]
        for method_name in METHODS:
            model = (Ridge(alpha=1.0) if method_name == METHODS[0] else
                     HistGradientBoostingRegressor(
                         max_depth=6, max_iter=200, learning_rate=.05,
                         l2_regularization=.01, random_state=20261148))
            model.fit(x_train, target_train)
            prediction = model.predict(x_val)
            error = math.sqrt(float(np.mean((prediction - target_val) ** 2)))
            rows.append({"feature": feature_name, "method": method_name,
                         "geometry_val_rmse": error,
                         "train_mean_constant_rmse": baseline_rmse,
                         "rmse_over_constant": error / baseline_rmse,
                         "prediction_sd": float(prediction.std(ddof=1))})
            predictions[f"{feature_name}__{method_name}"] = prediction
    if len(rows) != 8:
        raise ValueError("V48 fixed feature/method grid incomplete")
    output.mkdir(parents=True)
    vectors_path = output / "predictions.npz"
    np.savez_compressed(vectors_path, geometry_val_indices=geometry_val_ids,
                        pi_target=target_val, pi_train_mean=np.asarray(target_train.mean()),
                        frozen_predicted_z=frozen_val, **predictions)
    result = {
        "status": "LRKZ_V48_FIXED_IEEE_PI_FEATURE_PREDICTABILITY_DIAGNOSTIC",
        "train_geometry_centers": len(train_ids),
        "geometry_validation_centers": len(geometry_val_ids),
        "features": FEATURES, "methods": METHODS, "rows": rows,
        "true_z_oracle_feature_not_deployable": True,
        "frozen_predicted_z_feature_neural_inference_only": True,
        "supervised_validation_or_test_inputs_used": False,
        "new_external_geometry_confirmation_required": True,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "dataset": sha(dataset_path),
            "v34_targets": sha(v34_path), "v43_targets": sha(v43_path),
            "v46_targets": sha(v46_path), "v46_verification": sha(verification_path),
            "frozen_predictor": sha(checkpoint_path),
            "frozen_predictor_metric": sha(metric_path),
            "predictions": sha(vectors_path), "code": sha(Path(__file__)),
        },
        "claim_boundary": "Train-side feature diagnosis on V46 geometry validation. Exact physical states are an oracle feature only. Frozen predicted states require no solver at inference, but any selected model needs a new independent geometry probe and matched end-to-end controls.",
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "rows": result["rows"]}, indent=2))


if __name__ == "__main__":
    main()
