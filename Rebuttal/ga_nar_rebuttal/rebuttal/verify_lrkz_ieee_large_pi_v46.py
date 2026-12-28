"""Replay nine V46 large-budget pi-only controllers on geometry validation."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.train_lrkz_ieee_expanded_controller_v43 import mapped_pi
from rebuttal.train_lrkz_v26_controller_pilot import heads


VARIANTS = ("physics_true", "projector_random", "random_quantile_matched")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return math.sqrt(float(np.mean((prediction - target) ** 2)))


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_large_pi_controller_v46.json"
    config = json.loads(config_path.read_text())
    target_verification_path = root / config["v46_target_verification"]
    target_verified = json.loads(target_verification_path.read_text())
    v34_path = root / config["v34_targets"]
    v40_path = root / config["v40_quantile_targets"]
    v43_path = root / config["v43_targets"]
    v46_path = root / config["v46_targets"]
    dataset_path = root / config["dataset"]
    if (target_verified["status"] != "PASS_LRKZ_V46_11264_TRAIN_ONLY_GEOMETRY_BUDGET" or
            target_verified["source_hashes"]["targets"] != sha(v46_path)):
        raise ValueError("V46 physical target bank is not independently verified")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale, output_dim = (
            data["q"], data["q_mean"], data["q_scale"], data["z"].shape[1])
    with np.load(v34_path, allow_pickle=False) as old:
        old_ids, old_pi, projectors = (
            old["center_indices"], old["pi"], old["projectors"])
    with np.load(v43_path, allow_pickle=False) as mid:
        mid_ids, mid_pi = mid["center_indices"], mid["pi"]
    with np.load(v46_path, allow_pickle=False) as new:
        new_ids, new_pi = new["center_indices"], new["pi"]
        if not np.array_equal(projectors, new["projectors"]):
            raise ValueError("V46 projector bank differs")
    with np.load(v40_path, allow_pickle=False) as matched:
        old_matched = matched["pi_matched"]
    train_ids = np.r_[old_ids, mid_ids[:2048], new_ids[:8192]]
    validation_ids = new_ids[8192:]
    if len(train_ids) != 11264 or len(validation_ids) != 256:
        raise ValueError("V46 train/geometry validation counts changed")
    x = torch.from_numpy(((q[validation_ids] - q_mean) / q_scale).astype(np.float32)).double()
    model_root = root / "rebuttal_runs/LRKZ_IEEE_LARGE_PI_CONTROLLER_V46"
    torch.set_num_threads(4)
    rows = []
    for variant in VARIANTS:
        for seed in (0, 1, 2):
            index = 0 if variant == "physics_true" else seed + 1
            if variant == "physics_true":
                train_target = np.r_[old_pi[0], mid_pi[0, :2048], new_pi[0, :8192]]
                target = new_pi[0, 8192:]
            elif variant == "projector_random":
                train_target = np.r_[old_pi[index], mid_pi[index, :2048], new_pi[index, :8192]]
                target = new_pi[index, 8192:]
            else:
                train_target = np.r_[
                    old_matched[seed],
                    mapped_pi(mid_pi[index, :2048], old_pi[index], old_pi[0]),
                    mapped_pi(new_pi[index, :8192], old_pi[index], old_pi[0]),
                ]
                target = mapped_pi(new_pi[index, 8192:], old_pi[index], old_pi[0])
            folder = model_root / variant / str(seed)
            metric_path, checkpoint_path, vector_path = (folder / name for name in
                ("metrics.json", "checkpoint.pt", "geometry_validation.npz"))
            metric = json.loads(metric_path.read_text())
            if (metric["status"] != "LRKZ_V46_LARGE_PI_CONTROLLER_GEOMETRY_VALIDATION_ONLY" or
                    metric["variant"] != variant or metric["seed"] != seed or
                    metric["source_hashes"]["config"] != sha(config_path) or
                    metric["source_hashes"]["v46_targets"] != sha(v46_path) or
                    metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                    metric["source_hashes"]["vectors"] != sha(vector_path) or
                    metric["geometry_train_count"] != 11264 or
                    metric["geometry_validation_count"] != 256 or
                    metric["prediction_backbone_trained"] or
                    metric["supervised_validation_or_test_used_for_selection"] or
                    metric["external_confirmation_used"]):
                raise ValueError(f"V46 frozen controller source changed: {folder}")
            with np.load(vector_path, allow_pickle=False) as vectors:
                indices, pi_hat, saved_target = (
                    vectors["center_indices"], vectors["pi_prediction"], vectors["pi_target"])
            if (not np.array_equal(indices, validation_ids) or
                    not np.allclose(saved_target, target, rtol=0, atol=1e-12)):
                raise ValueError("V46 geometry target vectors changed")
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model = PaperFaithfulGANR(x.shape[1], output_dim, projectors[index], "relu",
                                      adapter_scale=config["adapter_scale"])
            model.load_state_dict(payload["state_dict"], strict=True)
            model = model.double().eval()
            with torch.no_grad():
                _, replay = heads(model, x)
            constant = np.broadcast_to(train_target.mean(axis=0), target.shape)
            error, baseline = rmse(pi_hat, target), rmse(constant, target)
            if (not np.allclose(replay.numpy(), pi_hat, rtol=0, atol=1e-10) or
                    abs(error - metric["geometry_val_pi_rmse"]) > 1e-10 or
                    abs(baseline - metric["geometry_val_pi_constant_rmse"]) > 1e-10):
                raise ValueError(f"V46 prediction or constant baseline differs: {folder}")
            rows.append({"variant": variant, "seed": seed,
                         "pi_rmse_over_constant": error / baseline,
                         "checkpoint_sha256": sha(checkpoint_path),
                         "vectors_sha256": sha(vector_path)})
    if len(rows) != 9:
        raise ValueError("V46 controller verification incomplete")
    return {
        "status": "PASS_LRKZ_V46_NINE_PI_ONLY_CONTROLLER_GEOMETRY_VALIDATION_REPLAYS",
        "models": len(rows),
        "train_geometry_centers": 11264,
        "geometry_validation_centers": 256,
        "physical_pi_better_than_constant_seeds": sum(
            row["pi_rmse_over_constant"] < 1 for row in rows
            if row["variant"] == "physics_true"),
        "random_pi_better_than_constant_seeds": sum(
            row["pi_rmse_over_constant"] < 1 for row in rows
            if row["variant"] == "projector_random"),
        "rows": rows,
        "external_test_or_confirmation_used": False,
        "prediction_backbone_trained": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "target_verification": sha(target_verification_path),
                          "v34_targets": sha(v34_path), "v43_targets": sha(v43_path),
                          "v46_targets": sha(v46_path),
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
    print(json.dumps({"status": result["status"],
                      "physical_pi_better_than_constant_seeds":
                          result["physical_pi_better_than_constant_seeds"]}, indent=2))


if __name__ == "__main__":
    main()
