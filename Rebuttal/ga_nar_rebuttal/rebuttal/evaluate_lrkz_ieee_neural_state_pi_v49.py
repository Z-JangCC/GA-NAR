"""Confirm frozen-neural-state Ridge pi prediction on fresh V49 geometry targets."""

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


def frozen_state_predictions(model: PaperFaithfulGANR, x: np.ndarray) -> np.ndarray:
    parts = []
    with torch.no_grad():
        for start in range(0, len(x), 256):
            parts.append(model(torch.from_numpy(x[start:start + 256]).double()).numpy())
    return np.concatenate(parts)


def evaluate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_FROZEN_NEURAL_STATE_PI_RIDGE_CONFIRMATION_V49" or
            config["status"] != "LOCKED_BEFORE_V49_TARGET_GENERATION" or
            config["feature"] != "frozen_predicted_standardized_z" or
            config["estimator"] != "Ridge(alpha=1.0)" or
            config["train_geometry_centers"] != 11264 or
            config["projectors"] != ["physics_true", "projector_random_seed_0",
                                      "projector_random_seed_1", "projector_random_seed_2"] or
            not config["evaluation_only"] or
            config["true_physical_state_access_at_inference"] or
            config["solver_or_JVP_access_at_inference"] or
            config["supervised_validation_or_test_inputs_used"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V49 frozen neural-feature Ridge protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V49 Ridge evaluation exists: {output}")
    target_path = root / "rebuttal_runs/LRKZ_IEEE_NEURAL_STATE_CONFIRMATION_V49/targets.npz"
    verification_path = root / "audits/lrkz_ieee_neural_state_targets_v49_verification.json"
    verified = json.loads(verification_path.read_text())
    if (verified["status"] != "PASS_LRKZ_V49_FRESH_NEURAL_FEATURE_GEOMETRY_TARGETS" or
            verified["source_hashes"]["targets"] != sha(target_path)):
        raise ValueError("V49 physical target bank not independently verified")
    dataset_path = root / config["dataset"]
    v34_path = root / config["v34_targets"]
    v43_path = root / config["v43_targets"]
    v46_path = root / config["v46_targets"]
    checkpoint_path = root / config["frozen_neural_state_predictor"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    with np.load(v34_path, allow_pickle=False) as old:
        old_ids, old_pi, projector = (
            old["center_indices"], old["pi"], old["projectors"][0])
    with np.load(v43_path, allow_pickle=False) as mid:
        mid_ids, mid_pi = mid["center_indices"], mid["pi"]
    with np.load(v46_path, allow_pickle=False) as new:
        new_ids, new_pi = new["center_indices"], new["pi"]
    with np.load(target_path, allow_pickle=False) as confirm:
        confirm_ids, confirm_centers, target_pi = (
            confirm["center_indices"], confirm["centers"], confirm["pi"])
    train_ids = np.r_[old_ids, mid_ids[:2048], new_ids[:8192]]
    if (len(train_ids) != 11264 or
            not np.isin(np.r_[train_ids, confirm_ids], train).all() or
            np.intersect1d(np.r_[train_ids, confirm_ids], val).size or
            np.intersect1d(np.r_[train_ids, confirm_ids], test).size or
            np.intersect1d(train_ids, confirm_ids).size or
            not np.array_equal(confirm_centers, q[confirm_ids])):
        raise ValueError("V49 Ridge train/confirmation center split invalid")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = payload["state_dict"]
    output_dim = state["backbone.output.weight"].shape[0]
    model = PaperFaithfulGANR(q.shape[1], output_dim, projector,
                              "relu", adapter_scale=.1)
    model.load_state_dict(state, strict=True)
    model = model.double().eval()
    torch.set_num_threads(4)
    x_train = ((q[train_ids] - q_mean) / q_scale).astype(np.float32)
    x_confirm = ((q[confirm_ids] - q_mean) / q_scale).astype(np.float32)
    frozen_train = frozen_state_predictions(model, x_train)
    frozen_confirm = frozen_state_predictions(model, x_confirm)
    rows = []
    coefficients = {}
    predictions = {"center_indices": confirm_ids, "frozen_predicted_z": frozen_confirm}
    for projector_index, label in enumerate(config["projectors"]):
        train_target = np.r_[old_pi[projector_index, :, 0],
                             mid_pi[projector_index, :2048, 0],
                             new_pi[projector_index, :8192, 0]]
        target = target_pi[projector_index, :, 0]
        constant = float(train_target.mean())
        model = Ridge(alpha=1.0)
        model.fit(frozen_train, train_target)
        prediction = model.predict(frozen_confirm)
        error = math.sqrt(float(np.mean((prediction - target) ** 2)))
        baseline = math.sqrt(float(np.mean((constant - target) ** 2)))
        if not np.isfinite(prediction).all() or baseline <= 0:
            raise ValueError("V49 predicted pi or constant baseline invalid")
        rows.append({
            "projector": label,
            "pi_rmse": error, "pi_constant_rmse": baseline,
            "pi_rmse_over_constant": error / baseline,
            "predicted_pi_sd": float(prediction.std(ddof=1)),
            "target_pi_sd": float(target.std(ddof=1)),
            "train_target_mean": constant,
        })
        coefficients[f"{label}_coef"] = model.coef_
        coefficients[f"{label}_intercept"] = np.asarray(model.intercept_)
        predictions[f"{label}_pi_prediction"] = prediction
        predictions[f"{label}_pi_target"] = target
    output.mkdir(parents=True)
    coefficients_path = output / "ridge_coefficients.npz"
    vectors_path = output / "predictions.npz"
    np.savez_compressed(coefficients_path, **coefficients)
    np.savez_compressed(vectors_path, **predictions)
    result = {
        "status": "LRKZ_V49_FROZEN_NEURAL_FEATURE_RIDGE_PI_CONFIRMED",
        "train_geometry_centers": len(train_ids),
        "confirmation_centers": len(confirm_ids),
        "projectors": len(rows),
        "rows": rows,
        "true_physical_state_access_at_inference": False,
        "solver_or_JVP_access_at_inference": False,
        "test_or_validation_inputs_used_for_model_selection": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "dataset": sha(dataset_path),
            "v34_targets": sha(v34_path), "v43_targets": sha(v43_path),
            "v46_targets": sha(v46_path),
            "confirmation_targets": sha(target_path),
            "confirmation_verification": sha(verification_path),
            "frozen_predictor": sha(checkpoint_path),
            "ridge_coefficients": sha(coefficients_path),
            "predictions": sha(vectors_path),
            "code": sha(Path(__file__)),
        },
        "claim_boundary": "Fresh-center target recovery from frozen neural state prediction and Ridge. No true physical state, solver or JVP queried by inference path. This is descriptor-interface evidence within supervised train inputs, not matched end-to-end GA-NAR predictor gain.",
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "rows": result["rows"]}, indent=2))


if __name__ == "__main__":
    main()
