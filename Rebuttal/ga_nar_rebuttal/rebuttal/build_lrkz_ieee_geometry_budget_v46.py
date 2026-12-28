"""Build large train-only IEEE rank-4 physical and random geometry banks."""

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
    if (config["protocol_id"] != "LRKZ_IEEE_REVISED_RANK4_LARGE_GEOMETRY_BUDGET_V46" or
            config["status"] != "LOCKED_BEFORE_V46_TARGET_CONSTRUCTION" or
            config["new_train_centers"] != 8192 or
            config["new_geometry_validation_centers"] != 256 or
            config["combined_train_target_centers"] != 11264 or
            config["center_seed"] != 2026114601 or
            config["direction_seed"] != 2026114602 or
            config["hutchinson_seed"] != 2026114603 or
            config["rank"] != 4 or config["scale"] != .02 or
            config["directions_per_subspace"] != 4 or
            config["hutchinson_probes_per_center"] != 1024 or
            config["workers"] != 32 or config["chunk_size"] != 8 or
            config["supervised_validation_or_test_inputs_used"] or
            config["previous_probe_or_geometry_validation_ids_reused"] or
            not config["new_external_geometry_confirmation_required"] or
            not config["new_end_to_end_holdout_required_after_model_freeze"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V46 large geometry budget protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V46 geometry output exists: {output}")
    dataset_path = root / config["dataset"]
    v34_path = root / config["source_v34_targets"]
    v43_path = root / config["source_v43_targets"]
    v43_verification_path = root / config["source_v43_verification"]
    v42_path = root / config["excluded_v42_targets"]
    v45_path = root / config["excluded_v45_targets"]
    allocation_bank_path = root / config["source_old_allocation_bank"]
    v43_verified = json.loads(v43_verification_path.read_text())
    if (v43_verified["status"] != "PASS_LRKZ_V43_EXPANDED_TRAIN_ONLY_GEOMETRY_TARGETS" or
            v43_verified["source_hashes"]["targets"] != sha(v43_path)):
        raise ValueError("V46 source V43 geometry not verified")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(v34_path, allow_pickle=False) as source:
        v34_indices, projectors = source["center_indices"], source["projectors"]
    with np.load(v43_path, allow_pickle=False) as source:
        v43_indices = source["center_indices"]
        if not np.array_equal(projectors, source["projectors"]):
            raise ValueError("V46 V43 projector bank changed")
    with np.load(v42_path, allow_pickle=False) as source:
        v42_indices = source["center_indices"]
    with np.load(v45_path, allow_pickle=False) as source:
        v45_indices = source["center_indices"]
    with np.load(allocation_bank_path, allow_pickle=False) as source:
        old_raw = source["raw_scores"]
    dimension = q.shape[1]
    normalizer = float((dimension * old_raw.mean(axis=(1, 2))).mean())
    excluded = np.unique(np.r_[v34_indices, v43_indices, v42_indices, v45_indices])
    eligible = np.setdiff1d(train, excluded, assume_unique=False)
    count = config["new_train_centers"] + config["new_geometry_validation_centers"]
    indices = np.random.default_rng(config["center_seed"]).choice(
        eligible, count, replace=False)
    if (len(indices) != count or len(np.unique(indices)) != count or
            np.intersect1d(indices, excluded).size or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size):
        raise ValueError("V46 centers overlap prior geometry or supervised val/test")
    centers = q[indices]
    states = np.empty((count, len(retained) + len(removed)))
    states[:, retained] = z[indices]
    states[:, removed] = fixed
    physics = make_system("ieee118_acpf")
    residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(states, centers)])
    if residual.max() > 1e-8:
        raise ValueError("V46 physical source states invalid")
    latent = np.random.default_rng(config["direction_seed"]).normal(size=(count, 8, dimension))
    hutch = np.random.default_rng(config["hutchinson_seed"]).choice(
        [-1., 1.], size=(count, 1024, dimension))
    raw_parts, pi_parts, walls = [], [], []
    started = time.perf_counter()
    for index, projector in enumerate(projectors):
        directions = np.empty_like(latent)
        for sl, operator in ((slice(0, 4), projector),
                             (slice(4, 8), np.eye(dimension) - projector)):
            directions[:, sl] = latent[:, sl] @ operator.T
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        raw, valid, wall = response_bank(
            centers, states, q_scale, z_scale, retained, directions, hutch,
            config["scale"], config["workers"], config["chunk_size"])
        if not valid.all() or not np.isfinite(raw).all():
            raise ValueError(f"V46 projector {index} physical responses incomplete")
        raw_parts.append(raw)
        pi_parts.append(allocation(raw, dimension))
        walls.append(wall)
        print(f"V46 projector {index}/3 physical responses complete", flush=True)
    total = dimension * raw_parts[0].mean(axis=(1, 2))
    rho = total / (total + normalizer)
    pi = np.stack(pi_parts)
    if (not np.isfinite(rho).all() or
            not np.allclose(pi.sum(axis=-1), 1, rtol=0, atol=1e-10) or
            any(abs(np.trace(projector) - 4) > 1e-10 for projector in projectors)):
        raise ValueError("V46 target arrays invalid")
    output.mkdir(parents=True)
    target_path = output / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        rho=rho, pi=pi, projectors=projectors,
                        raw_scores=np.stack(raw_parts), center_residuals=residual,
                        old_rho_normalizer=np.asarray(normalizer))
    result = {
        "status": "LRKZ_V46_LARGE_TRAIN_AND_GEOMETRY_VALIDATION_TARGETS",
        "new_train_centers": 8192,
        "new_geometry_validation_centers": 256,
        "total_train_target_centers": 11264,
        "projectors": 4, "rank": 4, "scale": .02,
        "prior_geometry_center_overlap": 0,
        "supervised_validation_or_test_center_overlap": 0,
        "max_center_residual": float(residual.max()),
        "physical_pi_dominant_sd_train": float(pi[0, :8192, 0].std(ddof=1)),
        "physical_pi_dominant_sd_geometry_validation": float(pi[0, 8192:, 0].std(ddof=1)),
        "response_wall_sec_by_projector": walls,
        "total_wall_sec": time.perf_counter() - started,
        "geometry_targets_used_for_model_training_or_selection": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "dataset": sha(dataset_path),
            "v34_targets": sha(v34_path), "v43_targets": sha(v43_path),
            "v43_verification": sha(v43_verification_path),
            "v42_excluded": sha(v42_path), "v45_excluded": sha(v45_path),
            "allocation_bank": sha(allocation_bank_path),
            "targets": sha(target_path), "code": sha(Path(__file__)),
        },
        "claim_boundary": "Train-side geometry budget extension using 8192 new physical-response targets and 256 excluded geometry-validation targets. Four fixed rank-4 projector arms are recomputed. No supervised validation/test input or new model outcome is used.",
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
    print(json.dumps({"status": result["status"],
                      "train_targets": result["total_train_target_centers"],
                      "geometry_validation_centers": result["new_geometry_validation_centers"]}, indent=2))


if __name__ == "__main__":
    main()
