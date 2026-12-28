"""Build fresh V47 IEEE geometry targets after V46 controller freeze."""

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
    if (config["protocol_id"] != "LRKZ_IEEE_LARGE_BUDGET_EXTERNAL_GEOMETRY_CONFIRMATION_V47" or
            config["status"] != "LOCKED_BEFORE_V47_TARGET_GENERATION" or
            config["center_count"] != 256 or config["center_seed"] != 2026114701 or
            config["direction_seed"] != 2026114702 or
            config["hutchinson_seed"] != 2026114703 or
            config["rank"] != 4 or config["scale"] != .02 or
            config["directions_per_subspace"] != 4 or
            config["hutchinson_probes_per_center"] != 1024 or
            config["workers"] != 32 or config["chunk_size"] != 8 or
            config["controller_cohorts"] != ["original_1024", "expanded_3072_pi_only",
                                              "large_11264_pi_only"] or
            config["variants"] != ["physics_true", "projector_random",
                                    "random_quantile_matched"] or
            config["seeds"] != [0, 1, 2] or
            not config["evaluation_only"] or
            not config["all_prior_geometry_centers_excluded"] or
            config["supervised_validation_or_test_inputs_used"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V47 external geometry protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V47 output exists: {output}")
    v46_verification_path = root / config["v46_target_verification"]
    controller_verification_path = root / config["v46_controller_verification"]
    v46_verified = json.loads(v46_verification_path.read_text())
    controller_verified = json.loads(controller_verification_path.read_text())
    v46_path = root / config["v46_targets"]
    if (v46_verified["status"] != "PASS_LRKZ_V46_11264_TRAIN_ONLY_GEOMETRY_BUDGET" or
            v46_verified["source_hashes"]["targets"] != sha(v46_path) or
            controller_verified["status"] !=
            "PASS_LRKZ_V46_NINE_PI_ONLY_CONTROLLER_GEOMETRY_VALIDATION_REPLAYS" or
            controller_verified["models"] != 9):
        raise ValueError("V47 source targets or frozen controllers not verified")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    bank_paths = {
        "v34": root / config["v34_targets"],
        "v42": root / config["v42_targets"],
        "v43": root / config["v43_targets"],
        "v45": root / config["v45_targets"],
        "v46": v46_path,
    }
    excluded_parts = []
    for path in bank_paths.values():
        with np.load(path, allow_pickle=False) as bank:
            excluded_parts.append(bank["center_indices"])
    excluded = np.unique(np.concatenate(excluded_parts))
    with np.load(bank_paths["v34"], allow_pickle=False) as old:
        projectors, old_pi = old["projectors"], old["pi"]
    with np.load(root / config["source_old_allocation_bank"], allow_pickle=False) as old:
        old_raw = old["raw_scores"]
    dimension = q.shape[1]
    normalizer = float((dimension * old_raw.mean(axis=(1, 2))).mean())
    eligible = np.setdiff1d(train, excluded, assume_unique=False)
    indices = np.random.default_rng(config["center_seed"]).choice(
        eligible, config["center_count"], replace=False)
    if (len(np.unique(indices)) != len(indices) or
            np.intersect1d(indices, excluded).size or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size):
        raise ValueError("V47 center selection overlaps prior geometry or val/test")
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
        raise ValueError("V47 source solver states invalid")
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
            raise ValueError(f"V47 projector {projector_index} response incomplete")
        raw_parts.append(raw)
        pi_parts.append(allocation(raw, dimension))
        walls.append(wall)
        print(f"V47 projector {projector_index}/3 physical targets complete", flush=True)
    total = dimension * raw_parts[0].mean(axis=(1, 2))
    rho = total / (total + normalizer)
    quantile_parts = []
    for seed in (0, 1, 2):
        dominant = np.interp(
            pi_parts[seed + 1][:, 0],
            np.sort(old_pi[seed + 1, :, 0]),
            np.sort(old_pi[0, :, 0]))
        quantile_parts.append(np.stack((dominant, 1 - dominant), axis=1))
    output.mkdir(parents=True)
    target_path = output / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        states=states, rho=rho, pi_physical=pi_parts[0],
                        pi_random=np.stack(pi_parts[1:]),
                        pi_quantile=np.stack(quantile_parts),
                        projectors=projectors, raw_scores=np.stack(raw_parts),
                        center_residuals=center_residual)
    result = {
        "status": "LRKZ_V47_EXTERNAL_GEOMETRY_TARGETS_UNEVALUATED",
        "centers": len(indices), "rank": 4, "projectors": 4,
        "prior_geometry_center_overlap": 0,
        "supervised_validation_or_test_center_overlap": 0,
        "max_center_residual": float(center_residual.max()),
        "physical_pi_dominant_sd": float(pi_parts[0][:, 0].std(ddof=1)),
        "response_wall_sec_by_projector": walls,
        "total_wall_sec": time.perf_counter() - started,
        "evaluation_only": True, "models_evaluated": False,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "dataset": sha(dataset_path),
            "v34_targets": sha(bank_paths["v34"]),
            "v42_targets": sha(bank_paths["v42"]),
            "v43_targets": sha(bank_paths["v43"]),
            "v45_targets": sha(bank_paths["v45"]),
            "v46_targets": sha(bank_paths["v46"]),
            "v46_verification": sha(v46_verification_path),
            "controller_verification": sha(controller_verification_path),
            "targets": sha(target_path), "code": sha(Path(__file__)),
        },
        "claim_boundary": "New physical descriptor targets at train-split IDs excluded from every prior geometry target bank. Evaluation-only for frozen controllers; not a supervised test-input or end-to-end predictor result.",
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
