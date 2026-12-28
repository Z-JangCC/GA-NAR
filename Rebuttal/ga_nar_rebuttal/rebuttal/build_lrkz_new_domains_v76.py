"""Build train/validation data and train-only P/R/U geometry for new domains."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_cross_system_data_v74 import sha
from rebuttal.build_lrkz_cross_system_geometry_v74 import (
    finite_difference_score, normalized, projector_from_scores,
)
from rebuttal.systems.cross_domain_v76 import load_system


def validate_config(config: dict, name: str) -> None:
    if (config["protocol_id"] != "LRKZ_THREE_NEW_CROSS_DOMAIN_EQUILIBRIA_V76" or
            config["status"] != "FROZEN_BEFORE_V76_GEOMETRY_AND_MODEL_OUTCOMES" or
            name not in config["systems"] or
            config["geometry_centers"] != 64 or
            config["response_scale"] != .01 or config["half_scale"] != .005 or
            not config["train_only_geometry"] or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("V76 prospective protocol invalid")


def build_data(root: Path, config_path: Path, output: Path, name: str) -> dict:
    config = json.loads(config_path.read_text())
    validate_config(config, name)
    folder = output / name
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    system = load_system(name)
    spec = config["systems"][name]
    if (system.parameter_dimension != spec["input_dimension"] or
            system.state_dimension != spec["state_dimension"]):
        raise ValueError("V76 system dimensions changed")
    q_train = system.sample_parameters(config["train_count"], spec["train_seed"])
    q_val = system.sample_parameters(config["validation_count"], spec["validation_seed"])
    z_train, z_val = system.solve_states(q_train), system.solve_states(q_val)
    if (not np.isfinite(z_train).all() or not np.isfinite(z_val).all() or
            max(np.max(np.abs(system.residual(z, q)))
                for z, q in zip(np.concatenate((z_train, z_val)),
                                np.concatenate((q_train, q_val)))) > 1e-8):
        raise ValueError(f"V76 solver data invalid: {name}")
    train_rows = {row.tobytes() for row in np.ascontiguousarray(q_train)}
    val_rows = {row.tobytes() for row in np.ascontiguousarray(q_val)}
    if (len(train_rows) != len(q_train) or len(val_rows) != len(q_val) or
            train_rows.intersection(val_rows)):
        raise ValueError(f"V76 train/validation overlap: {name}")
    q_mean, q_scale = q_train.mean(0), np.maximum(q_train.std(0), 1e-8)
    z_mean, z_scale = z_train.mean(0), np.maximum(z_train.std(0), 1e-8)
    folder.mkdir(parents=True)
    path = folder / "train_val.npz"
    np.savez_compressed(path, q_train=q_train, z_train=z_train,
                        q_val=q_val, z_val=z_val, q_mean=q_mean, q_scale=q_scale,
                        z_mean=z_mean, z_scale=z_scale)
    report = {"status": "LRKZ_V76_NEW_DOMAIN_TRAIN_VALIDATION_DATA",
              "system": name, "domain": spec["domain"],
              "train_count": len(q_train), "validation_count": len(q_val),
              "input_dimension": system.parameter_dimension,
              "state_dimension": system.state_dimension,
              "exact_input_overlap": 0, "test_labels_created_or_used": False,
              "source_hashes": {"config": sha(config_path),
                                "system_code": sha(root / "rebuttal/systems/cross_domain_v76.py"),
                                "data": sha(path), "builder": sha(Path(__file__))}}
    (folder / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def build_geometry(root: Path, config_path: Path, data_root: Path,
                   output: Path, name: str) -> dict:
    config = json.loads(config_path.read_text())
    validate_config(config, name)
    folder = output / name
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    data_path = data_root / name / "train_val.npz"
    data_manifest_path = data_root / name / "manifest.json"
    data_manifest = json.loads(data_manifest_path.read_text())
    if (data_manifest["source_hashes"]["config"] != sha(config_path) or
            data_manifest["source_hashes"]["data"] != sha(data_path) or
            data_manifest["test_labels_created_or_used"]):
        raise ValueError("V76 train-only source data changed")
    with np.load(data_path, allow_pickle=False) as data:
        q_train, z_train = data["q_train"], data["z_train"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
    system = load_system(name)
    system_index = list(config["systems"]).index(name)
    rng = np.random.default_rng(config["geometry_center_seed"] + system_index)
    indices = rng.choice(len(q_train), size=config["geometry_centers"], replace=False)
    centers, states = q_train[indices], z_train[indices]
    n, dimension = centers.shape
    directions = rng.normal(size=(n, config["response_directions"], dimension))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    scores = np.empty((n, config["response_directions"]))
    for i, q in enumerate(centers):
        for j, direction in enumerate(directions[i]):
            scores[i, j] = finite_difference_score(
                system, q, direction, config["response_scale"], q_scale, z_scale)
    if not np.isfinite(scores).all() or np.any(scores <= 0):
        raise ValueError(f"V76 global response scores invalid: {name}")
    physical, rank = projector_from_scores(directions, scores, config["rank_mass"])
    projectors = [physical]
    for seed in config["random_projector_seeds"]:
        basis, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(dimension, dimension)))
        projectors.append(basis[:, :rank] @ basis[:, :rank].T)
    projectors = np.stack(projectors)
    strength = dimension * scores.mean(axis=1)
    normalizer = float(strength.mean())
    rho = strength / (strength + normalizer)
    latent = np.random.default_rng(config["allocation_latent_seed"] + system_index).normal(
        size=(n, 2, config["allocation_directions_per_subspace"], dimension))
    pi_banks = []
    identity = np.eye(dimension)
    for projector in projectors:
        pi = np.empty((n, 2))
        for i, q in enumerate(centers):
            for branch, operator in enumerate((projector, identity - projector)):
                branch_scores = [finite_difference_score(
                    system, q, normalized(operator @ direction),
                    config["response_scale"], q_scale, z_scale)
                    for direction in latent[i, branch]]
                pi[i, branch] = (rank if branch == 0 else dimension - rank) * np.mean(branch_scores)
        pi /= pi.sum(axis=-1, keepdims=True)
        pi_banks.append(pi)
    pi = np.stack(pi_banks)
    if (not np.isfinite(pi).all() or np.any(pi <= 0) or
            not np.allclose(pi.sum(-1), 1, atol=1e-10, rtol=0) or
            any(not np.allclose(p @ p, p, atol=1e-10, rtol=0) for p in projectors)):
        raise ValueError(f"V76 projector/allocation invalid: {name}")
    primary, secondary = [], []
    for i in range(min(8, n)):
        for j, direction in enumerate(directions[i, :2]):
            primary.append(scores[i, j])
            secondary.append(finite_difference_score(
                system, centers[i], direction, config["half_scale"], q_scale, z_scale))
    primary, secondary = np.asarray(primary), np.asarray(secondary)
    gate_relative = float(np.linalg.norm(primary - secondary) / np.linalg.norm(secondary))
    if gate_relative > config["numeric_gate_relative_tolerance"]:
        raise ValueError(f"V76 response scale gate failed: {name}: {gate_relative}")
    folder.mkdir(parents=True)
    target_path = folder / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        states=states, global_directions=directions,
                        global_scores=scores, projectors=projectors,
                        rank=rank, rho=rho, pi=pi, normalizer=normalizer)
    report = {"status": "LRKZ_V76_NEW_DOMAIN_TRAIN_ONLY_GEOMETRY_GATE_PASS",
              "system": name, "centers": n, "rank": rank,
              "response_scale_gate_relative": gate_relative,
              "physical_pi_dominant_mean": float(pi[0, :, 0].mean()),
              "physical_pi_dominant_sd": float(pi[0, :, 0].std(ddof=1)),
              "random_pi_dominant_mean": [float(item[:, 0].mean()) for item in pi[1:]],
              "test_or_validation_targets_used": False,
              "source_hashes": {"config": sha(config_path),
                                "train_val_data": sha(data_path),
                                "data_manifest": sha(data_manifest_path),
                                "system_code": sha(root / "rebuttal/systems/cross_domain_v76.py"),
                                "targets": sha(target_path),
                                "builder": sha(Path(__file__))}}
    (folder / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "config", "data-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--system", required=True)
    parser.add_argument("--stage", choices=("data", "geometry"), required=True)
    args = parser.parse_args()
    if args.stage == "data":
        report = build_data(args.root.resolve(), args.config.resolve(),
                            args.out.resolve(), args.system)
    else:
        report = build_geometry(args.root.resolve(), args.config.resolve(),
                                args.data_root.resolve(), args.out.resolve(), args.system)
    print(json.dumps({"status": report["status"], "system": report["system"]}, indent=2))


if __name__ == "__main__":
    main()
