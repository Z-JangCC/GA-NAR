"""Read-only verification of V43 enlarged train/geometry-validation targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def allocate(raw: np.ndarray, rank: int, dimension: int) -> np.ndarray:
    dominant = rank * raw[:, :4].mean(axis=(1, 2))
    complement = (dimension - rank) * raw[:, 4:].mean(axis=(1, 2))
    pair = np.stack((dominant, complement), axis=1)
    return pair / pair.sum(axis=1, keepdims=True)


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_geometry_expansion_v43.json"
    target_path = root / "rebuttal_runs/LRKZ_IEEE_GEOMETRY_EXPANSION_V43/targets.npz"
    summary_path = target_path.with_name("summary.json")
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_V43_NEW_TRAIN_AND_GEOMETRY_VALIDATION_TARGETS" or
            summary["new_train_centers"] != 2048 or
            summary["new_geometry_validation_centers"] != 256 or
            summary["total_train_target_centers"] != 3072 or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["targets"] != sha(target_path) or
            summary["source_center_overlap"] or
            summary["prior_v42_center_overlap"] or
            summary["supervised_validation_or_test_center_overlap"] or
            summary["probe_targets_used_for_training_or_selection"] or
            summary["original_appendix_j_certified"]):
        raise ValueError("V43 summary invalid")
    source_paths = {
        "dataset": root / config["dataset"],
        "source_targets": root / config["source_targets"],
        "source_verification": root / config["source_target_verification"],
        "excluded_probe": root / config["excluded_probe_targets"],
        "excluded_verification": root / config["excluded_probe_verification"],
        "allocation_bank": root / config["source_physical_allocation_bank"],
    }
    if any(summary["source_hashes"][key] != sha(path) for key, path in source_paths.items()):
        raise ValueError("V43 source asset hash changed")
    with np.load(source_paths["dataset"], allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z_reduced = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(source_paths["source_targets"], allow_pickle=False) as old:
        old_indices = old["center_indices"]
        old_projectors = old["projectors"]
    with np.load(source_paths["excluded_probe"], allow_pickle=False) as old:
        probe_indices = old["center_indices"]
    with np.load(source_paths["allocation_bank"], allow_pickle=False) as old:
        old_raw = old["raw_scores"]
    with np.load(target_path, allow_pickle=False) as bank:
        indices, centers, rho, pi = (bank[key] for key in
                                     ("center_indices", "centers", "rho", "pi"))
        projectors, raw, center_residual, normalizer = (
            bank["projectors"], bank["raw_scores"],
            bank["center_residuals"], float(bank["old_rho_normalizer"]))
    count, dimension = centers.shape
    if (count != 2304 or raw.shape != (4, count, 8, 1024) or
            pi.shape != (4, count, 2) or rho.shape != (count,) or
            not np.array_equal(projectors, old_projectors) or
            not np.array_equal(centers, q[indices]) or
            not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            np.intersect1d(indices, old_indices).size or
            np.intersect1d(indices, probe_indices).size or
            not np.isfinite(raw).all() or not np.isfinite(pi).all() or
            center_residual.max() > 1e-8):
        raise ValueError("V43 target arrays or train-only split invalid")
    expected_normalizer = float((dimension * old_raw.mean(axis=(1, 2))).mean())
    expected_total = dimension * raw[0].mean(axis=(1, 2))
    expected_rho = expected_total / (expected_total + expected_normalizer)
    if (abs(normalizer - expected_normalizer) > 1e-12 or
            not np.allclose(rho, expected_rho, rtol=0, atol=1e-12) or
            any(not np.allclose(pi[index], allocate(raw[index], 4, dimension),
                                rtol=0, atol=1e-12) for index in range(4)) or
            any(abs(np.trace(projector) - 4) > 1e-10 for projector in projectors)):
        raise ValueError("V43 rho/pi or projector ranks do not replay")
    states = np.empty((count, len(retained) + len(removed)))
    states[:, retained] = z_reduced[indices]
    states[:, removed] = fixed
    physics = make_system("ieee118_acpf")
    latent = np.random.default_rng(config["direction_seed"]).normal(
        size=(count, 8, dimension))
    hutch = np.random.default_rng(config["hutchinson_seed"]).choice(
        [-1., 1.], size=(count, 1024, dimension))
    max_spot_error = 0.0
    spots = 0
    for projector_index, projector in enumerate(projectors):
        for center_index in (0, 1024, 2047, 2048, 2303):
            residual = np.linalg.norm(physics.residual(states[center_index], centers[center_index]))
            residual /= math.sqrt(physics.state_dimension)
            if abs(residual - center_residual[center_index]) > 1e-10:
                raise ValueError("V43 center state residual does not replay")
            for direction_index in (0, 4):
                operator = projector if direction_index < 4 else np.eye(dimension) - projector
                direction = latent[center_index, direction_index] @ operator.T
                direction /= np.linalg.norm(direction)
                scores, valid = response_scores_v2(
                    physics, states[center_index], centers[center_index],
                    q_scale, z_scale, retained, direction, config["scale"],
                    hutch[center_index])
                if not valid:
                    raise ValueError("V43 independent response spot invalid")
                gap = float(np.max(np.abs(scores - raw[projector_index, center_index, direction_index])))
                max_spot_error = max(max_spot_error, gap)
                spots += 1
    if max_spot_error > 1e-10:
        raise ValueError(f"V43 independent response spot gap {max_spot_error}")
    return {
        "status": "PASS_LRKZ_V43_EXPANDED_TRAIN_ONLY_GEOMETRY_TARGETS",
        "new_train_centers": 2048,
        "geometry_validation_centers": 256,
        "combined_train_centers": 3072,
        "projectors": 4,
        "response_spots": spots,
        "max_response_spot_abs_error": max_spot_error,
        "prior_target_or_probe_overlap": 0,
        "supervised_validation_or_test_inputs_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "summary": sha(summary_path),
                          "targets": sha(target_path), "verification_code": sha(Path(__file__))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "spots": result["response_spots"],
                      "max_spot_error": result["max_response_spot_abs_error"]}, indent=2))


if __name__ == "__main__":
    main()
