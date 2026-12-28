"""Independently replay frozen neural-state features and four V49 Ridge heads."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge

from rebuttal.model import PaperFaithfulGANR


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
    config_path = root / "configs/lrkz_ieee_neural_state_pi_confirmation_v49.json"
    target_path = root / "rebuttal_runs/LRKZ_IEEE_NEURAL_STATE_CONFIRMATION_V49/targets.npz"
    target_verification_path = root / "audits/lrkz_ieee_neural_state_targets_v49_verification.json"
    evaluation_root = root / "rebuttal_runs/LRKZ_IEEE_NEURAL_STATE_PI_EVAL_V49"
    summary_path = evaluation_root / "summary.json"
    coefficient_path = evaluation_root / "ridge_coefficients.npz"
    prediction_path = evaluation_root / "predictions.npz"
    config, target_verified, report = (json.loads(path.read_text()) for path in
        (config_path, target_verification_path, summary_path))
    if (target_verified["status"] != "PASS_LRKZ_V49_FRESH_NEURAL_FEATURE_GEOMETRY_TARGETS" or
            target_verified["source_hashes"]["targets"] != sha(target_path) or
            report["status"] != "LRKZ_V49_FROZEN_NEURAL_FEATURE_RIDGE_PI_CONFIRMED" or
            report["train_geometry_centers"] != 11264 or
            report["confirmation_centers"] != 256 or report["projectors"] != 4 or
            report["source_hashes"]["config"] != sha(config_path) or
            report["source_hashes"]["confirmation_targets"] != sha(target_path) or
            report["source_hashes"]["ridge_coefficients"] != sha(coefficient_path) or
            report["source_hashes"]["predictions"] != sha(prediction_path) or
            report["true_physical_state_access_at_inference"] or
            report["solver_or_JVP_access_at_inference"] or
            report["test_or_validation_inputs_used_for_model_selection"]):
        raise ValueError("V49 source, access or file hashes invalid")
    dataset_path = root / config["dataset"]
    old_path = root / config["v34_targets"]
    mid_path = root / config["v43_targets"]
    new_path = root / config["v46_targets"]
    checkpoint_path = root / config["frozen_neural_state_predictor"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    with np.load(old_path, allow_pickle=False) as old:
        old_ids, old_pi, projector = (
            old["center_indices"], old["pi"], old["projectors"][0])
    with np.load(mid_path, allow_pickle=False) as mid:
        mid_ids, mid_pi = mid["center_indices"], mid["pi"]
    with np.load(new_path, allow_pickle=False) as new:
        new_ids, new_pi = new["center_indices"], new["pi"]
    with np.load(target_path, allow_pickle=False) as target:
        confirm_ids, confirm_pi = target["center_indices"], target["pi"]
    train_ids = np.r_[old_ids, mid_ids[:2048], new_ids[:8192]]
    if (len(train_ids) != 11264 or len(confirm_ids) != 256 or
            not np.isin(np.r_[train_ids, confirm_ids], train).all() or
            np.intersect1d(train_ids, confirm_ids).size or
            np.intersect1d(confirm_ids, val).size or
            np.intersect1d(confirm_ids, test).size):
        raise ValueError("V49 train/confirmation center split invalid")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    output_dim = payload["state_dict"]["backbone.output.weight"].shape[0]
    model = PaperFaithfulGANR(q.shape[1], output_dim, projector, "relu",
                              adapter_scale=.1)
    model.load_state_dict(payload["state_dict"], strict=True)
    model = model.double().eval()
    torch.set_num_threads(4)
    x_train = ((q[train_ids] - q_mean) / q_scale).astype(np.float32)
    x_confirm = ((q[confirm_ids] - q_mean) / q_scale).astype(np.float32)
    feature_train = state_predictions(model, x_train)
    feature_confirm = state_predictions(model, x_confirm)
    rows = []
    recorded = {row["projector"]: row for row in report["rows"]}
    with np.load(coefficient_path, allow_pickle=False) as coefficients, np.load(
            prediction_path, allow_pickle=False) as predictions:
        if (not np.array_equal(predictions["center_indices"], confirm_ids) or
                not np.allclose(predictions["frozen_predicted_z"], feature_confirm,
                                rtol=0, atol=1e-10)):
            raise ValueError("V49 frozen neural state features do not replay")
        for projector_index, label in enumerate(config["projectors"]):
            train_target = np.r_[old_pi[projector_index, :, 0],
                                 mid_pi[projector_index, :2048, 0],
                                 new_pi[projector_index, :8192, 0]]
            target = confirm_pi[projector_index, :, 0]
            estimator = Ridge(alpha=1.0)
            estimator.fit(feature_train, train_target)
            prediction = estimator.predict(feature_confirm)
            frozen_prediction = (feature_confirm @ coefficients[f"{label}_coef"] +
                                 float(coefficients[f"{label}_intercept"]))
            error = math.sqrt(float(np.mean((prediction - target) ** 2)))
            baseline = math.sqrt(float(np.mean((train_target.mean() - target) ** 2)))
            row = recorded[label]
            if (not np.allclose(prediction, predictions[f"{label}_pi_prediction"],
                                rtol=0, atol=1e-10) or
                    not np.allclose(frozen_prediction, prediction, rtol=0, atol=1e-10) or
                    not np.allclose(target, predictions[f"{label}_pi_target"],
                                    rtol=0, atol=1e-12) or
                    abs(error - row["pi_rmse"]) > 1e-10 or
                    abs(baseline - row["pi_constant_rmse"]) > 1e-10 or
                    abs(error / baseline - row["pi_rmse_over_constant"]) > 1e-10):
                raise ValueError(f"V49 Ridge coefficients or prediction differ: {label}")
            rows.append({"projector": label, "pi_rmse_over_constant": error / baseline})
    if len(rows) != 4:
        raise ValueError("V49 four projector controls incomplete")
    return {
        "status": "PASS_LRKZ_V49_FROZEN_NEURAL_FEATURE_FOUR_RIDGE_REPLAYS",
        "projectors": len(rows), "train_geometry_centers": 11264,
        "confirmation_centers": 256, "rows": rows,
        "physical_rmse_over_constant": rows[0]["pi_rmse_over_constant"],
        "true_physical_state_access_at_inference": False,
        "solver_or_JVP_access_at_inference": False,
        "supervised_validation_or_test_inputs_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "confirmation_verification": sha(target_verification_path),
                          "evaluation": sha(summary_path),
                          "coefficients": sha(coefficient_path),
                          "predictions": sha(prediction_path),
                          "verification_code": sha(Path(__file__))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "rows": result["rows"]}, indent=2))


if __name__ == "__main__":
    main()
