"""Verify the V46 large-budget IEEE train-only geometry response bank."""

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


def allocation(raw: np.ndarray, dimension: int) -> np.ndarray:
    dominant = 4 * raw[:, :4].mean(axis=(1, 2))
    complement = (dimension - 4) * raw[:, 4:].mean(axis=(1, 2))
    pair = np.stack((dominant, complement), axis=1)
    return pair / pair.sum(axis=1, keepdims=True)


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_geometry_budget_v46.json"
    target_path = root / "rebuttal_runs/LRKZ_IEEE_GEOMETRY_BUDGET_V46/targets.npz"
    summary_path = target_path.with_name("summary.json")
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_V46_LARGE_TRAIN_AND_GEOMETRY_VALIDATION_TARGETS" or
            summary["new_train_centers"] != 8192 or
            summary["new_geometry_validation_centers"] != 256 or
            summary["total_train_target_centers"] != 11264 or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["targets"] != sha(target_path) or
            summary["prior_geometry_center_overlap"] or
            summary["supervised_validation_or_test_center_overlap"] or
            summary["geometry_targets_used_for_model_training_or_selection"] or
            summary["original_appendix_j_certified"]):
        raise ValueError("V46 geometry summary invalid")
    source_paths = {
        "dataset": root / config["dataset"],
        "v34_targets": root / config["source_v34_targets"],
        "v43_targets": root / config["source_v43_targets"],
        "v43_verification": root / config["source_v43_verification"],
        "v42_excluded": root / config["excluded_v42_targets"],
        "v45_excluded": root / config["excluded_v45_targets"],
        "allocation_bank": root / config["source_old_allocation_bank"],
    }
    if any(summary["source_hashes"][key] != sha(path) for key, path in source_paths.items()):
        raise ValueError("V46 source bank hashes changed")
    with np.load(source_paths["dataset"], allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(source_paths["v34_targets"], allow_pickle=False) as bank:
        v34_ids, reference_projectors = bank["center_indices"], bank["projectors"]
    with np.load(source_paths["v43_targets"], allow_pickle=False) as bank:
        v43_ids = bank["center_indices"]
    with np.load(source_paths["v42_excluded"], allow_pickle=False) as bank:
        v42_ids = bank["center_indices"]
    with np.load(source_paths["v45_excluded"], allow_pickle=False) as bank:
        v45_ids = bank["center_indices"]
    with np.load(source_paths["allocation_bank"], allow_pickle=False) as bank:
        old_raw = bank["raw_scores"]
    with np.load(target_path, allow_pickle=False) as bank:
        ids, centers, rho, pi = (bank[key] for key in
                                 ("center_indices", "centers", "rho", "pi"))
        projectors, raw, saved_residual = (
            bank["projectors"], bank["raw_scores"], bank["center_residuals"])
        normalizer = float(bank["old_rho_normalizer"])
    dimension = q.shape[1]
    if (len(ids) != 8448 or raw.shape != (4, 8448, 8, 1024) or
            pi.shape != (4, 8448, 2) or rho.shape != (8448,) or
            not np.array_equal(projectors, reference_projectors) or
            not np.array_equal(centers, q[ids]) or
            len(np.unique(ids)) != len(ids) or not np.isin(ids, train).all() or
            any(np.intersect1d(ids, other).size for other in
                (val, test, v34_ids, v43_ids, v42_ids, v45_ids)) or
            not np.isfinite(raw).all() or saved_residual.max() > 1e-8):
        raise ValueError("V46 geometry shapes, projectors or center exclusions invalid")
    expected_normalizer = float((dimension * old_raw.mean(axis=(1, 2))).mean())
    total = dimension * raw[0].mean(axis=(1, 2))
    if (abs(normalizer - expected_normalizer) > 1e-12 or
            not np.allclose(rho, total / (total + normalizer), rtol=0, atol=1e-12) or
            any(not np.allclose(pi[index], allocation(raw[index], dimension),
                                rtol=0, atol=1e-12) for index in range(4)) or
            any(abs(np.trace(projector) - 4) > 1e-10 for projector in projectors)):
        raise ValueError("V46 rho/pi or rank does not replay")
    states = np.empty((len(ids), len(retained) + len(removed)))
    states[:, retained] = z[ids]
    states[:, removed] = fixed
    physics = make_system("ieee118_acpf")
    latent = np.random.default_rng(config["direction_seed"]).normal(
        size=(len(ids), 8, dimension))
    hutch = np.random.default_rng(config["hutchinson_seed"]).choice(
        [-1., 1.], size=(len(ids), 1024, dimension))
    spots = 0
    max_error = 0.0
    for projector_index, projector in enumerate(projectors):
        for center_index in (0, 4096, 8191, 8192, 8447):
            residual = np.linalg.norm(physics.residual(states[center_index], centers[center_index]))
            residual /= math.sqrt(physics.state_dimension)
            if abs(residual - saved_residual[center_index]) > 1e-10:
                raise ValueError("V46 source physical state residual differs")
            for direction_index in (0, 4):
                operator = projector if direction_index < 4 else np.eye(dimension) - projector
                direction = latent[center_index, direction_index] @ operator.T
                direction /= np.linalg.norm(direction)
                scores, valid = response_scores_v2(
                    physics, states[center_index], centers[center_index],
                    q_scale, z_scale, retained, direction, config["scale"],
                    hutch[center_index])
                if not valid:
                    raise ValueError("V46 response spot invalid")
                gap = float(np.max(np.abs(scores - raw[projector_index, center_index, direction_index])))
                max_error = max(max_error, gap)
                spots += 1
    if max_error > 1e-10:
        raise ValueError(f"V46 response spot mismatch: {max_error}")
    return {
        "status": "PASS_LRKZ_V46_11264_TRAIN_ONLY_GEOMETRY_BUDGET",
        "new_train_centers": 8192,
        "new_geometry_validation_centers": 256,
        "combined_train_targets": 11264,
        "projectors": 4,
        "physical_response_spots": spots,
        "max_physical_response_spot_abs_error": max_error,
        "prior_center_overlap": 0,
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
    print(json.dumps({"status": result["status"], "spots": result["physical_response_spots"],
                      "max_spot_error": result["max_physical_response_spot_abs_error"]}, indent=2))


if __name__ == "__main__":
    main()
