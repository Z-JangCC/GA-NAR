"""Replay V47 frozen-controller predictions and fixed training-mean baselines."""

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
COHORTS = ("original_1024", "expanded_3072_pi_only", "large_11264_pi_only")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return math.sqrt(float(np.mean((prediction - target) ** 2)))


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_large_geometry_confirmation_v47.json"
    geometry_path = root / "rebuttal_runs/LRKZ_IEEE_LARGE_GEOMETRY_CONFIRMATION_V47/targets.npz"
    geometry_verification_path = root / "audits/lrkz_ieee_large_geometry_confirmation_v47_verification.json"
    evaluation_root = root / "rebuttal_runs/LRKZ_IEEE_LARGE_GEOMETRY_EVAL_V47"
    evaluation_path = evaluation_root / "summary.json"
    geometry_verified, evaluated = (json.loads(path.read_text()) for path in
                                    (geometry_verification_path, evaluation_path))
    if (geometry_verified["status"] != "PASS_LRKZ_V47_EXTERNAL_GEOMETRY_TARGETS" or
            geometry_verified["source_hashes"]["targets"] != sha(geometry_path) or
            evaluated["status"] != "LRKZ_V47_FROZEN_CONTROLLER_EXTERNAL_GEOMETRY_EVALUATED" or
            evaluated["models"] != 27 or evaluated["centers"] != 256 or
            tuple(evaluated["cohorts"]) != COHORTS or tuple(evaluated["variants"]) != VARIANTS or
            evaluated["source_hashes"]["config"] != sha(config_path) or
            evaluated["source_hashes"]["geometry_targets"] != sha(geometry_path) or
            evaluated["geometry_targets_used_for_training_or_selection"] or
            evaluated["supervised_validation_or_test_inputs_used"]):
        raise ValueError("V47 frozen model evaluation source invalid")
    v34_path = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz"
    v40_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TARGETS_V40/targets.npz"
    v43_path = root / "rebuttal_runs/LRKZ_IEEE_GEOMETRY_EXPANSION_V43/targets.npz"
    v46_path = root / "rebuttal_runs/LRKZ_IEEE_GEOMETRY_BUDGET_V46/targets.npz"
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    with np.load(geometry_path, allow_pickle=False) as geometry:
        centers, ids = geometry["centers"], geometry["center_indices"]
        physical_target, random_target, quantile_target = (
            geometry["pi_physical"], geometry["pi_random"], geometry["pi_quantile"])
        projectors = geometry["projectors"]
    with np.load(v34_path, allow_pickle=False) as old:
        old_pi = old["pi"]
    with np.load(v40_path, allow_pickle=False) as old:
        old_matched = old["pi_matched"]
    with np.load(v43_path, allow_pickle=False) as mid:
        mid_pi = mid["pi"]
    with np.load(v46_path, allow_pickle=False) as new:
        new_pi = new["pi"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale = data["q"], data["q_mean"], data["q_scale"]
        output_dim = data["z"].shape[1]
    if not np.array_equal(centers, q[ids]):
        raise ValueError("V47 center IDs do not replay")
    x = torch.from_numpy(((centers - q_mean) / q_scale).astype(np.float32)).double()
    roots = {
        "original_1024": (root / "rebuttal_runs/LRKZ_IEEE_MODULATION_TRAIN_V36",
                          root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TRAIN_V40"),
        "expanded_3072_pi_only": (root / "rebuttal_runs/LRKZ_IEEE_PI_ONLY_CONTROLLER_V44", None),
        "large_11264_pi_only": (root / "rebuttal_runs/LRKZ_IEEE_LARGE_PI_CONTROLLER_V46", None),
    }
    statuses = {
        "expanded_3072_pi_only": "LRKZ_V44_PI_ONLY_GEOMETRY_VALIDATION_CONTROLLER",
        "large_11264_pi_only": "LRKZ_V46_LARGE_PI_CONTROLLER_GEOMETRY_VALIDATION_ONLY",
    }
    records = {(row["cohort"], row["variant"], row["seed"]): row
               for row in evaluated["rows"]}
    if len(records) != 27:
        raise ValueError("V47 duplicate or missing model rows")
    torch.set_num_threads(4)
    checked = {}
    for cohort in COHORTS:
        for variant in VARIANTS:
            for seed in (0, 1, 2):
                key = (cohort, variant, seed)
                row = records[key]
                index = 0 if variant == "physics_true" else seed + 1
                if variant == "physics_true":
                    target, old_train = physical_target, old_pi[0]
                    mid_train, new_train = mid_pi[0, :2048], new_pi[0, :8192]
                elif variant == "projector_random":
                    target, old_train = random_target[seed], old_pi[index]
                    mid_train, new_train = mid_pi[index, :2048], new_pi[index, :8192]
                else:
                    target, old_train = quantile_target[seed], old_matched[seed]
                    mid_train = mapped_pi(mid_pi[index, :2048], old_pi[index], old_pi[0])
                    new_train = mapped_pi(new_pi[index, :8192], old_pi[index], old_pi[0])
                train_target = (
                    old_train if cohort == "original_1024" else
                    np.r_[old_train, mid_train] if cohort == "expanded_3072_pi_only" else
                    np.r_[old_train, mid_train, new_train])
                expected_constant = np.broadcast_to(train_target.mean(axis=0), target.shape)
                primary_root, quantile_root = roots[cohort]
                if cohort == "original_1024":
                    checkpoint_path = (
                        quantile_root / "relu" / str(seed) / "checkpoint.pt"
                        if variant == "random_quantile_matched" else
                        primary_root / "relu" / variant / str(seed) / "checkpoint.pt")
                else:
                    checkpoint_path = primary_root / variant / str(seed) / "checkpoint.pt"
                vector_path = (evaluation_root / cohort / variant / str(seed) /
                               "descriptor_predictions.npz")
                if (row["checkpoint_sha256"] != sha(checkpoint_path) or
                        row["vectors_sha256"] != sha(vector_path) or
                        row["geometry_targets_sha256"] != sha(geometry_path)):
                    raise ValueError(f"V47 checkpoint/vector hash differs: {key}")
                with np.load(vector_path, allow_pickle=False) as vectors:
                    saved_ids, pi_hat, saved_target, saved_constant = (
                        vectors["center_indices"], vectors["pi_prediction"],
                        vectors["pi_target"], vectors["pi_constant"])
                if (not np.array_equal(saved_ids, ids) or
                        not np.allclose(saved_target, target, rtol=0, atol=1e-12) or
                        not np.allclose(saved_constant, expected_constant, rtol=0, atol=1e-12)):
                    raise ValueError(f"V47 held-out target/constant differs: {key}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x.shape[1], output_dim, projectors[index],
                                          "relu", adapter_scale=.1)
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    _, replay = heads(model, x)
                error, baseline = rmse(pi_hat, target), rmse(saved_constant, target)
                if (not np.allclose(replay.numpy(), pi_hat, rtol=0, atol=1e-10) or
                        abs(error - row["pi_rmse"]) > 1e-10 or
                        abs(baseline - row["pi_constant_rmse"]) > 1e-10 or
                        abs(error / baseline - row["pi_rmse_over_constant"]) > 1e-10):
                    raise ValueError(f"V47 frozen model prediction differs: {key}")
                checked[key] = error / baseline
    by_cohort = {
        cohort: sum(checked[(cohort, "physics_true", seed)] for seed in (0, 1, 2)) / 3
        for cohort in COHORTS
    }
    return {
        "status": "PASS_LRKZ_V47_27_FROZEN_CONTROLLER_EXTERNAL_GEOMETRY_REPLAYS",
        "models": 27, "centers": 256,
        "physical_pi_rmse_over_constant_by_cohort": by_cohort,
        "large_physical_better_than_constant_seed_pairs": sum(
            checked[("large_11264_pi_only", "physics_true", seed)] < 1
            for seed in (0, 1, 2)),
        "large_physical_better_than_old_seed_pairs": sum(
            checked[("large_11264_pi_only", "physics_true", seed)] <
            checked[("original_1024", "physics_true", seed)]
            for seed in (0, 1, 2)),
        "geometry_targets_used_for_training_or_selection": False,
        "supervised_validation_or_test_inputs_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "geometry_verification": sha(geometry_verification_path),
            "evaluation": sha(evaluation_path), "verification_code": sha(Path(__file__)),
        },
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
                      "physical_pi_ratios": result["physical_pi_rmse_over_constant_by_cohort"],
                      "large_physical_better_than_constant_seeds":
                          result["large_physical_better_than_constant_seed_pairs"]}, indent=2))


if __name__ == "__main__":
    main()
