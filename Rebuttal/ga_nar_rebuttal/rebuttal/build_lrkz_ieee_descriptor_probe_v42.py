"""Compute physical/random/quantile pi on train-only geometry probe centers."""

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
    if (config["protocol_id"] != "LRKZ_IEEE_TRAIN_SPLIT_DISJOINT_GEOMETRY_PROBE_V42" or
            config["status"] != "LOCKED_BEFORE_V42_PROBE_TARGET_CONSTRUCTION" or
            config["center_count"] != 256 or config["center_seed"] != 2026114201 or
            config["scale"] != .02 or config["directions_per_subspace"] != 4 or
            config["hutchinson_probes_per_center"] != 1024 or
            config["direction_seed"] != 2026114202 or config["hutchinson_seed"] != 2026114203 or
            config["workers"] != 32 or config["chunk_size"] != 8 or
            config["probe_targets_used_for_training_or_selection"] or
            not config["supervised_train_inputs_allowed"] or
            config["geometry_target_center_overlap_allowed"] or
            config["test_or_validation_inputs_allowed"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V42 geometry-probe protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V42 output exists: {output}")
    dataset_path = root / config["dataset"]
    source_path = root / config["source_targets"]
    quantile_path = root / config["source_quantile_targets"]
    source_verification_path = root / config["source_target_verification"]
    quantile_verification_path = root / config["source_quantile_verification"]
    source_verified = json.loads(source_verification_path.read_text())
    quantile_verified = json.loads(quantile_verification_path.read_text())
    if (source_verified["status"] != "PASS_LRKZ_V34_REVISED_GATE_IEEE_PHYSICAL_RANDOM_TARGETS" or
            source_verified["source_hashes"]["targets"] != sha(source_path) or
            quantile_verified["status"] != "PASS_LRKZ_V40_TRAIN_ONLY_QUANTILE_RANDOM_TARGETS" or
            quantile_verified["source_hashes"]["targets"] != sha(quantile_path)):
        raise ValueError("V42 source geometry targets changed")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z_reduced = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(source_path, allow_pickle=False) as source:
        used_indices = source["center_indices"]
        projectors, train_pi = source["projectors"], source["pi"]
    with np.load(quantile_path, allow_pickle=False) as quantile:
        if not np.array_equal(projectors[1:], quantile["projectors"]):
            raise ValueError("V42 quantile and physical projector banks differ")
    eligible = np.setdiff1d(train, used_indices, assume_unique=False)
    indices = np.random.default_rng(config["center_seed"]).choice(
        eligible, config["center_count"], replace=False)
    if (np.intersect1d(indices, used_indices).size or np.intersect1d(indices, val).size or
            np.intersect1d(indices, test).size):
        raise ValueError("V42 geometry probe split invalid")
    centers = q[indices]
    states = np.empty((len(indices), len(retained) + len(removed)))
    states[:, retained] = z_reduced[indices]
    states[:, removed] = fixed
    physics = make_system("ieee118_acpf")
    center_residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension) for state, parameter in zip(states, centers)])
    if center_residual.max() > 1e-8:
        raise ValueError("V42 stored physical probe solutions invalid")
    count, dimension = centers.shape
    latent = np.random.default_rng(config["direction_seed"]).normal(size=(count, 8, dimension))
    hutch = np.random.default_rng(config["hutchinson_seed"]).choice(
        [-1., 1.], size=(count, config["hutchinson_probes_per_center"], dimension))
    raws, pi_targets, walls = [], [], []
    started = time.perf_counter()
    for index, projector in enumerate(projectors):
        local = np.empty_like(latent)
        for sl, operator in ((slice(0, 4), projector),
                             (slice(4, 8), np.eye(dimension) - projector)):
            local[:, sl] = latent[:, sl] @ operator.T
        local /= np.linalg.norm(local, axis=-1, keepdims=True)
        raw, valid, wall = response_bank(
            centers, states, q_scale, z_scale, retained, local, hutch,
            config["scale"], config["workers"], config["chunk_size"])
        if not valid.all() or not np.isfinite(raw).all():
            raise ValueError(f"V42 physical response bank incomplete: {index}")
        raws.append(raw)
        pi_targets.append(allocation(raw, 4, dimension))
        walls.append(wall)
        print(f"V42 projector {index}/3 response complete", flush=True)
    mapped = []
    for seed in (0, 1, 2):
        sorted_random = np.sort(train_pi[seed + 1, :, 0])
        sorted_physical = np.sort(train_pi[0, :, 0])
        if not np.all(np.diff(sorted_random) > 0):
            raise ValueError("V42 train random pi quantiles contain ties")
        dominant = np.interp(pi_targets[seed + 1][:, 0], sorted_random, sorted_physical)
        mapped.append(np.stack((dominant, 1 - dominant), axis=1))
    output.mkdir(parents=True, exist_ok=True)
    bank_path = output / "targets.npz"
    np.savez_compressed(bank_path, center_indices=indices, centers=centers,
                        states=states, pi_physical=pi_targets[0],
                        pi_random=np.stack(pi_targets[1:]),
                        pi_quantile=np.stack(mapped),
                        projectors=projectors, raw_scores=np.stack(raws),
                        center_residuals=center_residual)
    result = {
        "status": "LRKZ_V42_DISJOINT_TRAIN_GEOMETRY_TARGETS_UNEVALUATED",
        "centers": count, "rank": 4, "projectors": 4,
        "source_center_overlap": 0,
        "validation_or_test_center_overlap": 0,
        "max_center_residual": float(center_residual.max()),
        "physical_pi_dominant_sd": float(pi_targets[0][:, 0].std(ddof=1)),
        "random_pi_dominant_sd": [float(item[:, 0].std(ddof=1)) for item in pi_targets[1:]],
        "quantile_pi_dominant_sd": [float(item[:, 0].std(ddof=1)) for item in mapped],
        "response_wall_sec_by_projector": walls,
        "total_wall_sec": time.perf_counter() - started,
        "probe_targets_used_for_training_or_selection": False,
        "supervised_train_inputs_but_new_geometry_targets": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                          "source_targets": sha(source_path),
                          "quantile_targets": sha(quantile_path),
                          "source_verification": sha(source_verification_path),
                          "quantile_verification": sha(quantile_verification_path),
                          "targets": sha(bank_path), "code": sha(Path(__file__))},
        "claim_boundary": "New descriptor targets on supervised-train inputs excluded from V34/V40 geometry-target centers. This is target generalization within the supervised train population, not an independent end-to-end test holdout."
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
    print(json.dumps({"status": result["status"], "centers": result["centers"],
                      "physical_pi_sd": result["physical_pi_dominant_sd"]}, indent=2))


if __name__ == "__main__":
    main()
