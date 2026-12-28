"""Replay 27 frozen IEEE controller pi predictions on V45 new geometry targets."""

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
COHORTS = ("original_1024", "expanded_balanced", "expanded_pi_only")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return math.sqrt(float(np.mean((prediction - target) ** 2)))


def verify(root: Path) -> dict:
    geometry_path = root / "rebuttal_runs/LRKZ_IEEE_EXTERNAL_GEOMETRY_V45/targets.npz"
    geometry_verification_path = root / "audits/lrkz_ieee_external_geometry_v45_verification.json"
    evaluation_root = root / "rebuttal_runs/LRKZ_IEEE_EXTERNAL_GEOMETRY_EVAL_V45"
    evaluation_path = evaluation_root / "summary.json"
    geometry_verified, evaluated = (json.loads(path.read_text()) for path in
                                    (geometry_verification_path, evaluation_path))
    if (geometry_verified["status"] != "PASS_LRKZ_V45_FRESH_TRAIN_SPLIT_GEOMETRY_TARGETS" or
            geometry_verified["source_hashes"]["targets"] != sha(geometry_path) or
            evaluated["status"] != "LRKZ_V45_FROZEN_IEEE_CONTROLLER_EXTERNAL_GEOMETRY_EVALUATED" or
            evaluated["models"] != 27 or evaluated["centers"] != 256 or
            tuple(evaluated["cohorts"]) != COHORTS or tuple(evaluated["variants"]) != VARIANTS or
            evaluated["source_hashes"]["geometry_targets"] != sha(geometry_path) or
            evaluated["geometry_targets_used_for_training_or_selection"] or
            evaluated["supervised_validation_or_test_inputs_used"]):
        raise ValueError("V45 frozen controller evaluation source invalid")
    source_path = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34/targets.npz"
    quantile_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TARGETS_V40/targets.npz"
    expanded_path = root / "rebuttal_runs/LRKZ_IEEE_GEOMETRY_EXPANSION_V43/targets.npz"
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    with np.load(geometry_path, allow_pickle=False) as geometry:
        centers, indices = geometry["centers"], geometry["center_indices"]
        physical_target, random_target, quantile_target = (
            geometry["pi_physical"], geometry["pi_random"], geometry["pi_quantile"])
        projectors = geometry["projectors"]
    with np.load(source_path, allow_pickle=False) as old:
        old_pi = old["pi"]
    with np.load(quantile_path, allow_pickle=False) as matched:
        old_matched = matched["pi_matched"]
    with np.load(expanded_path, allow_pickle=False) as new:
        new_pi = new["pi"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, q_mean, q_scale, output_dim = (
            data["q"], data["q_mean"], data["q_scale"], data["z"].shape[1])
    if not np.array_equal(centers, q[indices]):
        raise ValueError("V45 geometry center arrays changed")
    x = torch.from_numpy(((centers - q_mean) / q_scale).astype(np.float32)).double()
    reference_root = root / "rebuttal_runs/LRKZ_IEEE_MODULATION_TRAIN_V36"
    quantile_root = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TRAIN_V40"
    expanded_balanced_root = root / "rebuttal_runs/LRKZ_IEEE_EXPANDED_CONTROLLER_V43"
    expanded_pi_root = root / "rebuttal_runs/LRKZ_IEEE_PI_ONLY_CONTROLLER_V44"
    records = {(row["cohort"], row["variant"], row["seed"]): row
               for row in evaluated["rows"]}
    if len(records) != 27:
        raise ValueError("V45 duplicate or missing controller rows")
    torch.set_num_threads(4)
    checked = {}
    for cohort in COHORTS:
        for variant in VARIANTS:
            for seed in (0, 1, 2):
                key = (cohort, variant, seed)
                row = records[key]
                index = 0 if variant == "physics_true" else seed + 1
                if variant == "physics_true":
                    target, old_train, new_train = physical_target, old_pi[0], new_pi[0, :2048]
                elif variant == "projector_random":
                    target, old_train, new_train = (
                        random_target[seed], old_pi[index], new_pi[index, :2048])
                else:
                    target, old_train = quantile_target[seed], old_matched[seed]
                    new_train = mapped_pi(new_pi[index, :2048], old_pi[index], old_pi[0])
                train_values = old_train if cohort == "original_1024" else np.r_[old_train, new_train]
                expected_constant = np.broadcast_to(train_values.mean(axis=0), target.shape)
                if cohort == "original_1024":
                    checkpoint_path = (quantile_root / "relu" / str(seed) / "checkpoint.pt"
                                       if variant == "random_quantile_matched" else
                                       reference_root / "relu" / variant / str(seed) / "checkpoint.pt")
                elif cohort == "expanded_balanced":
                    checkpoint_path = expanded_balanced_root / variant / str(seed) / "checkpoint.pt"
                else:
                    checkpoint_path = expanded_pi_root / variant / str(seed) / "checkpoint.pt"
                vectors_path = (evaluation_root / cohort / variant / str(seed) /
                                "descriptor_predictions.npz")
                if (row["checkpoint_sha256"] != sha(checkpoint_path) or
                        row["vectors_sha256"] != sha(vectors_path) or
                        row["geometry_targets_sha256"] != sha(geometry_path)):
                    raise ValueError(f"V45 checkpoint or vector hash changed: {key}")
                with np.load(vectors_path, allow_pickle=False) as vectors:
                    saved_indices, pi_hat, pi_target, pi_constant = (vectors[name] for name in
                        ("center_indices", "pi_prediction", "pi_target", "pi_constant"))
                if (not np.array_equal(saved_indices, indices) or
                        not np.allclose(pi_target, target, rtol=0, atol=1e-12) or
                        not np.allclose(pi_constant, expected_constant, rtol=0, atol=1e-12)):
                    raise ValueError(f"V45 target or fixed train-mean constant changed: {key}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x.shape[1], output_dim, projectors[index],
                                          "relu", adapter_scale=.1)
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    _, replay = heads(model, x)
                error, baseline = rmse(pi_hat, target), rmse(pi_constant, target)
                if (not np.allclose(replay.numpy(), pi_hat, rtol=0, atol=1e-10) or
                        abs(error - row["pi_rmse"]) > 1e-10 or
                        abs(baseline - row["pi_constant_rmse"]) > 1e-10 or
                        abs(error / baseline - row["pi_rmse_over_constant"]) > 1e-10):
                    raise ValueError(f"V45 frozen controller replay differs: {key}")
                checked[key] = error / baseline
    by_cohort = {}
    for cohort in COHORTS:
        by_cohort[cohort] = {
            variant: sum(checked[(cohort, variant, seed)] for seed in (0, 1, 2)) / 3
            for variant in VARIANTS
        }
    physical_seed_improvement = sum(
        checked[("expanded_pi_only", "physics_true", seed)] <
        checked[("original_1024", "physics_true", seed)]
        for seed in (0, 1, 2))
    return {
        "status": "PASS_LRKZ_V45_27_FROZEN_CONTROLLER_EXTERNAL_GEOMETRY_REPLAYS",
        "models": len(checked), "centers": 256,
        "by_cohort_physical_pi_rmse_over_constant": {
            cohort: by_cohort[cohort]["physics_true"] for cohort in COHORTS},
        "expanded_pi_only_beats_original_physical_seed_pairs": physical_seed_improvement,
        "supervised_train_inputs_but_geometry_targets_disjoint": True,
        "geometry_targets_used_for_training_or_selection": False,
        "supervised_validation_or_test_inputs_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "geometry_targets": sha(geometry_path),
            "geometry_verification": sha(geometry_verification_path),
            "evaluation_summary": sha(evaluation_path),
            "verification_code": sha(Path(__file__)),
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
                      "physical_pi_ratios": result["by_cohort_physical_pi_rmse_over_constant"],
                      "physical_seed_improvement": result["expanded_pi_only_beats_original_physical_seed_pairs"]},
                     indent=2))


if __name__ == "__main__":
    main()
