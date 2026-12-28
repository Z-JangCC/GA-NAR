"""Build fresh train-split physical geometry targets for frozen controller confirmation."""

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
    if (config["protocol_id"] != "LRKZ_IEEE_EXTERNAL_TRAIN_SPLIT_GEOMETRY_CONFIRMATION_V45" or
            config["status"] != "LOCKED_BEFORE_V45_TARGET_GENERATION" or
            config["center_count"] != 256 or config["center_seed"] != 2026114501 or
            config["direction_seed"] != 2026114502 or
            config["hutchinson_seed"] != 2026114503 or
            config["rank"] != 4 or config["scale"] != .02 or
            config["directions_per_subspace"] != 4 or
            config["hutchinson_probes_per_center"] != 1024 or
            config["workers"] != 32 or config["chunk_size"] != 8 or
            not config["evaluation_only"] or
            not config["all_prior_geometry_centers_excluded"] or
            config["supervised_validation_or_test_inputs_used"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V45 geometry-confirmation protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V45 geometry target output exists: {output}")
    dataset_path = root / config["dataset"]
    source_path = root / config["source_projector_targets"]
    quantile_path = root / config["source_quantile_targets"]
    v42_path = root / config["excluded_v42_targets"]
    v43_path = root / config["excluded_v43_targets"]
    allocation_bank_path = root / config["source_old_allocation_bank"]
    verification_path = root / "audits/lrkz_ieee_geometry_expansion_v43_verification.json"
    verification = json.loads(verification_path.read_text())
    if (verification["status"] != "PASS_LRKZ_V43_EXPANDED_TRAIN_ONLY_GEOMETRY_TARGETS" or
            verification["source_hashes"]["targets"] != sha(v43_path)):
        raise ValueError("V45 excluded V43 bank is not verified")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(source_path, allow_pickle=False) as old, np.load(v42_path, allow_pickle=False) as v42, np.load(v43_path, allow_pickle=False) as v43:
        excluded = np.unique(np.r_[old["center_indices"], v42["center_indices"], v43["center_indices"]])
        projectors, old_pi = old["projectors"], old["pi"]
    with np.load(quantile_path, allow_pickle=False) as old_quantile:
        if not np.array_equal(projectors[1:], old_quantile["projectors"]):
            raise ValueError("V45 quantile random projectors changed")
    with np.load(allocation_bank_path, allow_pickle=False) as old_allocation:
        old_raw = old_allocation["raw_scores"]
    dimension = q.shape[1]
    normalizer = float((dimension * old_raw.mean(axis=(1, 2))).mean())
    eligible = np.setdiff1d(train, excluded, assume_unique=False)
    indices = np.random.default_rng(config["center_seed"]).choice(
        eligible, config["center_count"], replace=False)
    if (np.intersect1d(indices, excluded).size or
            np.intersect1d(indices, val).size or
            np.intersect1d(indices, test).size):
        raise ValueError("V45 centers overlap prior geometry or supervised val/test")
    centers = q[indices]
    states = np.empty((len(indices), len(retained) + len(removed)))
    states[:, retained] = z[indices]
    states[:, removed] = fixed
    physics = make_system("ieee118_acpf")
    center_residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension)
        for state, parameter in zip(states, centers)])
    if center_residual.max() > 1e-8:
        raise ValueError("V45 source solver states invalid")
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
            raise ValueError(f"V45 projector {projector_index} response incomplete")
        raw_parts.append(raw)
        pi_parts.append(allocation(raw, dimension))
        walls.append(wall)
        print(f"V45 projector {projector_index}/3 physical targets complete", flush=True)
    physical_total = dimension * raw_parts[0].mean(axis=(1, 2))
    rho = physical_total / (physical_total + normalizer)
    quantile_parts = []
    for seed in (0, 1, 2):
        random_train = np.sort(old_pi[seed + 1, :, 0])
        physical_train = np.sort(old_pi[0, :, 0])
        dominant = np.interp(pi_parts[seed + 1][:, 0], random_train, physical_train)
        quantile_parts.append(np.stack((dominant, 1 - dominant), axis=1))
    output.mkdir(parents=True)
    target_path = output / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        states=states, rho=rho, pi_physical=pi_parts[0],
                        pi_random=np.stack(pi_parts[1:]),
                        pi_quantile=np.stack(quantile_parts),
                        projectors=projectors, raw_scores=np.stack(raw_parts),
                        center_residuals=center_residual)
    report = {
        "status": "LRKZ_V45_EXTERNAL_GEOMETRY_TARGETS_UNEVALUATED",
        "centers": len(indices), "rank": 4, "projectors": 4,
        "prior_geometry_center_overlap": 0,
        "supervised_validation_or_test_center_overlap": 0,
        "max_center_residual": float(center_residual.max()),
        "physical_pi_dominant_sd": float(pi_parts[0][:, 0].std(ddof=1)),
        "response_wall_sec_by_projector": walls,
        "total_wall_sec": time.perf_counter() - started,
        "evaluation_only": True,
        "models_evaluated": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "dataset": sha(dataset_path),
            "source_targets": sha(source_path), "quantile_targets": sha(quantile_path),
            "excluded_v42": sha(v42_path), "excluded_v43": sha(v43_path),
            "source_allocation_bank": sha(allocation_bank_path),
            "target": sha(target_path), "code": sha(Path(__file__)),
        },
        "claim_boundary": "Physical descriptor targets at new train-split center IDs excluded from all prior geometry supervision and probes. No supervised val/test inputs or model selection use. Not an end-to-end solver holdout.",
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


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
