"""Build new IEEE physical/random geometry targets for frozen-state-feature Ridge."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.run_abok_v19_ieee_independent_gate import response_bank


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def allocation(raw: np.ndarray, dimension: int) -> np.ndarray:
    dominant = 4 * raw[:, :4].mean(axis=(1, 2))
    complement = (dimension - 4) * raw[:, 4:].mean(axis=(1, 2))
    pair = np.stack((dominant, complement), axis=1)
    return pair / pair.sum(axis=1, keepdims=True)


def build(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_FROZEN_NEURAL_STATE_PI_RIDGE_CONFIRMATION_V49" or
            config["status"] != "LOCKED_BEFORE_V49_TARGET_GENERATION" or
            config["center_count"] != 256 or config["center_seed"] != 2026114901 or
            config["direction_seed"] != 2026114902 or
            config["hutchinson_seed"] != 2026114903 or
            config["rank"] != 4 or config["scale"] != .02 or
            config["directions_per_subspace"] != 4 or
            config["hutchinson_probes_per_center"] != 1024 or
            config["workers"] != 32 or config["chunk_size"] != 8 or
            config["train_geometry_centers"] != 11264 or
            config["feature"] != "frozen_predicted_standardized_z" or
            config["estimator"] != "Ridge(alpha=1.0)" or
            not config["evaluation_only"] or
            not config["all_prior_geometry_centers_excluded"] or
            config["true_physical_state_access_at_inference"] or
            config["solver_or_JVP_access_at_inference"] or
            config["supervised_validation_or_test_inputs_used"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V49 neural-feature geometry protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V49 target output exists: {output}")
    v48_verification_path = root / config["v48_verification"]
    v48 = json.loads(v48_verification_path.read_text())
    if (v48["status"] != "PASS_LRKZ_V48_EIGHT_FIXED_PI_FEATURE_REPLAYS" or
            v48["models"] != 8 or
            v48["deployable_frozen_prediction_ridge_ratio"] >= 1):
        raise ValueError("V49 preselected V48 feature is not verified")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    bank_paths = {key: root / config[f"{key}_targets"]
                  for key in ("v34", "v42", "v43", "v45", "v46", "v47")}
    excluded_parts = []
    for path in bank_paths.values():
        with np.load(path, allow_pickle=False) as bank:
            excluded_parts.append(bank["center_indices"])
    excluded = np.unique(np.concatenate(excluded_parts))
    with np.load(bank_paths["v34"], allow_pickle=False) as old:
        projectors = old["projectors"]
    old_allocation_path = root / config["source_old_allocation_bank"]
    with np.load(old_allocation_path, allow_pickle=False) as old:
        old_raw = old["raw_scores"]
    dimension = q.shape[1]
    normalizer = float((dimension * old_raw.mean(axis=(1, 2))).mean())
    eligible = np.setdiff1d(train, excluded, assume_unique=False)
    indices = np.random.default_rng(config["center_seed"]).choice(
        eligible, config["center_count"], replace=False)
    if (len(np.unique(indices)) != len(indices) or
            np.intersect1d(indices, excluded).size or
            np.intersect1d(indices, val).size or
            np.intersect1d(indices, test).size):
        raise ValueError("V49 center selection overlaps prior geometry or val/test")
    centers = q[indices]
    states = np.empty((len(indices), len(retained) + len(removed)))
    states[:, retained] = z[indices]
    states[:, removed] = fixed
    physics = make_system("ieee118_acpf")
    residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension) for state, parameter in zip(states, centers)])
    if residual.max() > 1e-8:
        raise ValueError("V49 physical source states invalid")
    latent = np.random.default_rng(config["direction_seed"]).normal(
        size=(len(indices), 8, dimension))
    hutch = np.random.default_rng(config["hutchinson_seed"]).choice(
        [-1., 1.], size=(len(indices), 1024, dimension))
    raw_parts, pi_parts, walls = [], [], []
    started = time.perf_counter()
    for projector_index, projector in enumerate(projectors):
        directions = np.empty_like(latent)
        for sl, operator in ((slice(0, 4), projector),
                             (slice(4, 8), np.eye(dimension) - projector)):
            directions[:, sl] = latent[:, sl] @ operator.T
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        raw, valid, wall = response_bank(
            centers, states, q_scale, z_scale, retained, directions, hutch,
            config["scale"], config["workers"], config["chunk_size"])
        if not valid.all() or not np.isfinite(raw).all():
            raise ValueError(f"V49 projector {projector_index} response incomplete")
        raw_parts.append(raw)
        pi_parts.append(allocation(raw, dimension))
        walls.append(wall)
        print(f"V49 projector {projector_index}/3 physical targets complete", flush=True)
    total = dimension * raw_parts[0].mean(axis=(1, 2))
    rho = total / (total + normalizer)
    output.mkdir(parents=True)
    target_path = output / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        states=states, rho=rho, pi=np.stack(pi_parts),
                        projectors=projectors, raw_scores=np.stack(raw_parts),
                        center_residuals=residual)
    result = {
        "status": "LRKZ_V49_NEW_NEURAL_FEATURE_GEOMETRY_TARGETS_UNEVALUATED",
        "centers": len(indices), "rank": 4, "projectors": 4,
        "prior_geometry_center_overlap": 0,
        "supervised_validation_or_test_center_overlap": 0,
        "max_center_residual": float(residual.max()),
        "physical_pi_dominant_sd": float(pi_parts[0][:, 0].std(ddof=1)),
        "response_wall_sec_by_projector": walls,
        "total_wall_sec": time.perf_counter() - started,
        "evaluation_only": True, "models_evaluated": False,
        "true_physical_state_access_at_inference": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "v48_verification": sha(v48_verification_path),
            "dataset": sha(dataset_path),
            **{f"{key}_targets": sha(path) for key, path in bank_paths.items()},
            "allocation_bank": sha(old_allocation_path),
            "targets": sha(target_path), "code": sha(Path(__file__)),
        },
        "claim_boundary": "New physical descriptor targets on train-split IDs excluded from all earlier geometry target banks. Frozen neural features and Ridge will be evaluated without true state or solver/JVP at inference; this is not an end-to-end supervised test result.",
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "centers": result["centers"]}, indent=2))


if __name__ == "__main__":
    main()
