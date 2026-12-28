"""Build new train-only rank-4 IEEE geometry targets and a held-out geometry validation bank."""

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


def allocation(raw: np.ndarray, rank: int, dimension: int) -> np.ndarray:
    dominant = rank * raw[:, :4].mean(axis=(1, 2))
    complement = (dimension - rank) * raw[:, 4:].mean(axis=(1, 2))
    pair = np.stack((dominant, complement), axis=1)
    return pair / pair.sum(axis=1, keepdims=True)


def build(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_REVISED_RANK4_GEOMETRY_EXPANSION_V43" or
            config["status"] != "LOCKED_BEFORE_V43_TARGET_CONSTRUCTION" or
            config["new_train_centers"] != 2048 or
            config["new_geometry_validation_centers"] != 256 or
            config["center_seed"] != 2026114301 or
            config["direction_seed"] != 2026114302 or
            config["hutchinson_seed"] != 2026114303 or
            config["rank"] != 4 or config["scale"] != .02 or
            config["directions_per_subspace"] != 4 or
            config["hutchinson_probes_per_center"] != 1024 or
            config["workers"] != 32 or config["chunk_size"] != 8 or
            config["train_target_total"] != 3072 or
            config["supervised_validation_or_test_inputs_used"] or
            config["prior_v42_probe_inputs_used"] or
            not config["future_external_confirmation_required"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V43 geometry expansion protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V43 output exists: {output}")
    dataset_path = root / config["dataset"]
    source_path = root / config["source_targets"]
    source_verification_path = root / config["source_target_verification"]
    excluded_probe_path = root / config["excluded_probe_targets"]
    excluded_verification_path = root / config["excluded_probe_verification"]
    allocation_bank_path = root / config["source_physical_allocation_bank"]
    source_verified = json.loads(source_verification_path.read_text())
    excluded_verified = json.loads(excluded_verification_path.read_text())
    if (source_verified["status"] != "PASS_LRKZ_V34_REVISED_GATE_IEEE_PHYSICAL_RANDOM_TARGETS" or
            source_verified["source_hashes"]["targets"] != sha(source_path) or
            excluded_verified["status"] != "PASS_LRKZ_V42_DISJOINT_TRAIN_GEOMETRY_PROBE" or
            excluded_verified["source_hashes"]["targets"] != sha(excluded_probe_path)):
        raise ValueError("V43 fixed source projector or excluded probe changed")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(source_path, allow_pickle=False) as source:
        old_indices = source["center_indices"]
        projectors = source["projectors"]
    with np.load(excluded_probe_path, allow_pickle=False) as probe:
        probe_indices = probe["center_indices"]
    with np.load(allocation_bank_path, allow_pickle=False) as allocation_bank:
        if not np.array_equal(allocation_bank["center_indices"], old_indices):
            raise ValueError("V43 rho normalizer bank centers differ from V34")
        old_raw = allocation_bank["raw_scores"]
    dimension = q.shape[1]
    normalizer = float((dimension * old_raw.mean(axis=(1, 2))).mean())
    if normalizer <= 0 or projectors.shape != (4, dimension, dimension):
        raise ValueError("V43 physical normalizer or projectors invalid")
    excluded = np.union1d(old_indices, probe_indices)
    eligible = np.setdiff1d(train, excluded, assume_unique=False)
    count = config["new_train_centers"] + config["new_geometry_validation_centers"]
    indices = np.random.default_rng(config["center_seed"]).choice(
        eligible, count, replace=False)
    if (np.intersect1d(indices, excluded).size or
            np.intersect1d(indices, val).size or
            np.intersect1d(indices, test).size or
            len(np.unique(indices)) != count):
        raise ValueError("V43 centers are not unique train-only and disjoint")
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
        raise ValueError("V43 source physical states have high residual")
    latent = np.random.default_rng(config["direction_seed"]).normal(
        size=(count, 8, dimension))
    hutch = np.random.default_rng(config["hutchinson_seed"]).choice(
        [-1., 1.], size=(count, config["hutchinson_probes_per_center"], dimension))
    raw_parts = []
    pi_parts = []
    wall_parts = []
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
            raise ValueError(f"V43 physical response incomplete: projector {projector_index}")
        raw_parts.append(raw)
        pi_parts.append(allocation(raw, config["rank"], dimension))
        wall_parts.append(wall)
        print(f"V43 projector {projector_index}/3 physical responses complete", flush=True)
    physical_total = dimension * raw_parts[0].mean(axis=(1, 2))
    rho = physical_total / (physical_total + normalizer)
    pi = np.stack(pi_parts)
    if (not np.isfinite(rho).all() or
            not np.allclose(pi.sum(axis=-1), 1, rtol=0, atol=1e-10) or
            any(abs(np.trace(projector) - 4) > 1e-10 for projector in projectors)):
        raise ValueError("V43 geometry target arrays invalid")
    output.mkdir(parents=True)
    path = output / "targets.npz"
    np.savez_compressed(path, center_indices=indices, centers=centers,
                        rho=rho, pi=pi, projectors=projectors,
                        raw_scores=np.stack(raw_parts), center_residuals=residual,
                        old_rho_normalizer=np.asarray(normalizer))
    result = {
        "status": "LRKZ_V43_NEW_TRAIN_AND_GEOMETRY_VALIDATION_TARGETS",
        "new_train_centers": config["new_train_centers"],
        "new_geometry_validation_centers": config["new_geometry_validation_centers"],
        "source_target_centers": len(old_indices),
        "total_train_target_centers": len(old_indices) + config["new_train_centers"],
        "rank": 4, "scale": config["scale"],
        "source_center_overlap": 0, "prior_v42_center_overlap": 0,
        "supervised_validation_or_test_center_overlap": 0,
        "max_center_residual": float(residual.max()),
        "physical_pi_dominant_sd_train": float(pi[0, :config["new_train_centers"], 0].std(ddof=1)),
        "physical_pi_dominant_sd_geometry_validation": float(pi[0, config["new_train_centers"]:, 0].std(ddof=1)),
        "response_wall_sec_by_projector": wall_parts,
        "total_wall_sec": time.perf_counter() - started,
        "probe_targets_used_for_training_or_selection": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "dataset": sha(dataset_path),
            "source_targets": sha(source_path),
            "source_verification": sha(source_verification_path),
            "excluded_probe": sha(excluded_probe_path),
            "excluded_verification": sha(excluded_verification_path),
            "allocation_bank": sha(allocation_bank_path),
            "targets": sha(path), "code": sha(Path(__file__)),
        },
        "claim_boundary": "New physical response targets on supervised-train inputs, with 2048 added train targets and 256 geometry-validation targets; no supervised val/test input used. This does not certify original Appendix J or end-to-end benefit.",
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
                      "train_centers": result["total_train_target_centers"],
                      "geometry_validation_centers": result["new_geometry_validation_centers"]}, indent=2))


if __name__ == "__main__":
    main()
