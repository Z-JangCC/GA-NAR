"""Build train-only physical and rank-matched random response geometry."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import (
    extract_dominant_response_subspace, project_response_operator,
)
from rebuttal.build_lrkz_cross_system_data_v74 import load_system, sha


def normalized(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if not norm > 1e-12:
        raise ValueError("projected response direction is degenerate")
    return v / norm


def exact_score(system, state: np.ndarray, direction: np.ndarray,
                q_scale: np.ndarray, z_scale: np.ndarray) -> float:
    jacobian = system.state_jacobian(state)
    inverse = np.linalg.inv(jacobian)
    state_direction = inverse @ (q_scale * direction)
    if system.benchmark_id == "coupled_duffing":
        curvature = 6.0 * system.cubic_coefficient * state
    elif system.benchmark_id == "allen_cahn_2d":
        curvature = 6.0 * system.cubic * state
    elif system.benchmark_id == "shallow_water_2d":
        curvature = (2.0 * system.gravity_nonlinearity +
                     6.0 * system.cubic_correction * state)
    else:
        raise ValueError("exact polynomial score requested for unsupported system")
    response = -((inverse * (curvature * state_direction)[None, :]) @ inverse)
    response *= q_scale[None, :] / z_scale[:, None]
    return float(np.sum(response * response) / system.state_dimension)


def finite_difference_score(system, parameter: np.ndarray, direction: np.ndarray,
                            h: float, q_scale: np.ndarray,
                            z_scale: np.ndarray) -> float:
    def standardized_jacobian(q):
        state = system.solve_state(q)
        operator = -np.linalg.solve(system.state_jacobian(state, q),
                                    system.parameter_jacobian(state, q))
        return (operator * q_scale[None, :]) / z_scale[:, None]

    plus = standardized_jacobian(parameter + h * q_scale * direction)
    minus = standardized_jacobian(parameter - h * q_scale * direction)
    response = (plus - minus) / (2.0 * h)
    return float(np.sum(response * response) / system.state_dimension)


def response_score(system, parameter: np.ndarray, state: np.ndarray,
                   direction: np.ndarray, h: float,
                   q_scale: np.ndarray, z_scale: np.ndarray) -> float:
    if system.benchmark_id == "nonlinear_resistor_4x4":
        return finite_difference_score(system, parameter, direction, h, q_scale, z_scale)
    return exact_score(system, state, direction, q_scale, z_scale)


def projector_from_scores(directions: np.ndarray, scores: np.ndarray,
                          mass: float) -> tuple[np.ndarray, int]:
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / len(scores)
    corrected, _, _ = project_response_operator(moment)
    projector, rank, _ = extract_dominant_response_subspace(corrected, mass=mass)
    if not 1 <= rank < directions.shape[-1]:
        raise ValueError(f"nontrivial response projector unavailable: {rank}")
    return projector, rank


def build(root: Path, config_path: Path, data_root: Path,
          output: Path, system_name: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_FOUR_SYSTEM_PHYSICAL_ORIGIN_EXTENSION_V74" or
            config["status"] != "FROZEN_BEFORE_V74_GEOMETRY_AND_MODEL_OUTCOMES" or
            system_name not in config["systems"] or
            config["geometry_centers"] != 64 or
            config["response_directions"] != 8 or
            config["allocation_directions_per_subspace"] != 2 or
            config["response_scale"] != .01 or
            config["gate_half_scale"] != .005 or
            not config["train_only_geometry"] or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("V74 geometry protocol invalid")
    folder = output / system_name
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    data_path = data_root / system_name / "train_val.npz"
    data_manifest = json.loads((data_root / system_name / "manifest.json").read_text())
    if (data_manifest["source_hashes"]["data"] != sha(data_path) or
            data_manifest["source_hashes"]["config"] != sha(config_path) or
            data_manifest["test_labels_created_or_used"]):
        raise ValueError("V74 train-only data manifest invalid")
    with np.load(data_path, allow_pickle=False) as data:
        q_train, z_train = data["q_train"], data["z_train"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
    system = load_system(root, config, system_name)
    system_index = list(config["systems"]).index(system_name)
    rng = np.random.default_rng(config["geometry_center_seed"] + system_index)
    indices = rng.choice(len(q_train), size=config["geometry_centers"], replace=False)
    centers, states = q_train[indices], z_train[indices]
    n, dimension = centers.shape
    directions = rng.normal(size=(n, config["response_directions"], dimension))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    latent = np.random.default_rng(config["allocation_latent_seed"] + system_index).normal(
        size=(n, 2, config["allocation_directions_per_subspace"], dimension))
    scores = np.empty((n, config["response_directions"]))
    for i, (q, z) in enumerate(zip(centers, states)):
        for j, direction in enumerate(directions[i]):
            scores[i, j] = response_score(system, q, z, direction,
                                          config["response_scale"], q_scale, z_scale)
    if not np.isfinite(scores).all() or np.any(scores <= 0):
        raise ValueError(f"V74 global response scores invalid: {system_name}")
    physical, rank = projector_from_scores(directions, scores, config["rank_mass"])
    random_projectors = []
    for seed in config["random_projector_seeds"]:
        basis, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(dimension, dimension)))
        random_projectors.append(basis[:, :rank] @ basis[:, :rank].T)
    projectors = np.stack([physical, *random_projectors])
    strength = dimension * scores.mean(axis=1)
    normalizer = float(strength.mean())
    rho = strength / (strength + normalizer)
    allocations = []
    identity = np.eye(dimension)
    for projector in projectors:
        pi = np.empty((n, 2))
        for i, (q, z) in enumerate(zip(centers, states)):
            for branch, operator in enumerate((projector, identity - projector)):
                local_scores = []
                for direction in latent[i, branch]:
                    local_scores.append(response_score(
                        system, q, z, normalized(operator @ direction),
                        config["response_scale"], q_scale, z_scale))
                pi[i, branch] = (rank if branch == 0 else dimension - rank) * np.mean(local_scores)
        pi /= pi.sum(axis=1, keepdims=True)
        allocations.append(pi)
    pi = np.stack(allocations)
    if (not np.isfinite(pi).all() or np.any(pi <= 0) or
            not np.allclose(pi.sum(-1), 1, rtol=0, atol=1e-10) or
            any(not np.allclose(p @ p, p, atol=1e-10, rtol=0) for p in projectors)):
        raise ValueError(f"V74 allocation/projector invalid: {system_name}")
    checks_primary, checks_secondary = [], []
    for i in range(min(8, n)):
        for direction in directions[i, :2]:
            checks_primary.append(response_score(system, centers[i], states[i], direction,
                                                 config["response_scale"], q_scale, z_scale))
            checks_secondary.append(finite_difference_score(
                system, centers[i], direction, config["gate_half_scale"], q_scale, z_scale))
    checks_primary = np.asarray(checks_primary)
    checks_secondary = np.asarray(checks_secondary)
    gate_relative = float(np.linalg.norm(checks_primary - checks_secondary) /
                          np.linalg.norm(checks_secondary))
    if not gate_relative <= config["numeric_gate_relative_tolerance"]:
        raise ValueError(f"V74 response derivative gate failed: {system_name}: {gate_relative}")
    folder.mkdir(parents=True)
    target_path = folder / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        states=states, global_directions=directions,
                        global_scores=scores, projectors=projectors,
                        rank=rank, rho=rho, pi=pi, normalizer=normalizer)
    report = {"status": "LRKZ_V74_TRAIN_ONLY_GEOMETRY_NUMERIC_GATE_PASS",
              "system": system_name, "center_count": n, "dimension": dimension,
              "rank": rank, "response_derivative_gate_relative": gate_relative,
              "gate_tolerance": config["numeric_gate_relative_tolerance"],
              "physical_pi_dominant_mean": float(pi[0, :, 0].mean()),
              "physical_pi_dominant_sd": float(pi[0, :, 0].std(ddof=1)),
              "random_pi_dominant_mean": [float(x[:, 0].mean()) for x in pi[1:]],
              "random_pi_dominant_sd": [float(x[:, 0].std(ddof=1)) for x in pi[1:]],
              "test_or_validation_targets_used": False,
              "source_hashes": {"config": sha(config_path), "train_val_data": sha(data_path),
                                "data_manifest": sha(data_root / system_name / "manifest.json"),
                                "targets": sha(target_path), "builder": sha(Path(__file__))}}
    (folder / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "config", "data-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--system", required=True)
    args = parser.parse_args()
    report = build(args.root.resolve(), args.config.resolve(),
                   args.data_root.resolve(), args.out.resolve(), args.system)
    print(json.dumps({key: report[key] for key in
                      ("status", "system", "center_count", "rank",
                       "response_derivative_gate_relative")}, indent=2))


if __name__ == "__main__":
    main()
