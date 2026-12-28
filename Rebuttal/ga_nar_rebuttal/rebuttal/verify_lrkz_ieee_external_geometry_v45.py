"""Verify fresh V45 geometry targets and physical response spot checks."""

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


def allocate(raw: np.ndarray, dimension: int) -> np.ndarray:
    dominant = 4 * raw[:, :4].mean(axis=(1, 2))
    complement = (dimension - 4) * raw[:, 4:].mean(axis=(1, 2))
    pair = np.stack((dominant, complement), axis=1)
    return pair / pair.sum(axis=1, keepdims=True)


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_external_geometry_v45.json"
    target_path = root / "rebuttal_runs/LRKZ_IEEE_EXTERNAL_GEOMETRY_V45/targets.npz"
    summary_path = target_path.with_name("summary.json")
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_V45_EXTERNAL_GEOMETRY_TARGETS_UNEVALUATED" or
            summary["centers"] != 256 or summary["rank"] != 4 or
            summary["projectors"] != 4 or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["target"] != sha(target_path) or
            summary["prior_geometry_center_overlap"] or
            summary["supervised_validation_or_test_center_overlap"] or
            not summary["evaluation_only"] or summary["models_evaluated"]):
        raise ValueError("V45 external geometry summary invalid")
    dataset_path = root / config["dataset"]
    source_path = root / config["source_projector_targets"]
    quantile_path = root / config["source_quantile_targets"]
    v42_path = root / config["excluded_v42_targets"]
    v43_path = root / config["excluded_v43_targets"]
    old_allocation_path = root / config["source_old_allocation_bank"]
    sources = {"dataset": dataset_path, "source_targets": source_path,
               "quantile_targets": quantile_path, "excluded_v42": v42_path,
               "excluded_v43": v43_path, "source_allocation_bank": old_allocation_path}
    if any(summary["source_hashes"][key] != sha(path) for key, path in sources.items()):
        raise ValueError("V45 source hashes changed")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z_reduced = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(source_path, allow_pickle=False) as source:
        old_indices, old_pi, source_projectors = (
            source["center_indices"], source["pi"], source["projectors"])
    with np.load(v42_path, allow_pickle=False) as probe:
        v42_indices = probe["center_indices"]
    with np.load(v43_path, allow_pickle=False) as expanded:
        v43_indices = expanded["center_indices"]
    with np.load(old_allocation_path, allow_pickle=False) as old:
        old_raw = old["raw_scores"]
    with np.load(target_path, allow_pickle=False) as bank:
        indices, centers, states = (bank[key] for key in
                                    ("center_indices", "centers", "states"))
        rho, physical, random, quantile = (bank[key] for key in
            ("rho", "pi_physical", "pi_random", "pi_quantile"))
        projectors, raw, center_residual = (
            bank["projectors"], bank["raw_scores"], bank["center_residuals"])
    dimension = q.shape[1]
    if (len(indices) != 256 or raw.shape != (4, 256, 8, 1024) or
            physical.shape != (256, 2) or random.shape != (3, 256, 2) or
            quantile.shape != (3, 256, 2) or
            not np.array_equal(projectors, source_projectors) or
            not np.array_equal(centers, q[indices]) or
            not np.isin(indices, train).all() or
            any(np.intersect1d(indices, other).size for other in
                (val, test, old_indices, v42_indices, v43_indices)) or
            not np.isfinite(raw).all() or center_residual.max() > 1e-8):
        raise ValueError("V45 target arrays or center exclusions invalid")
    normalizer = float((dimension * old_raw.mean(axis=(1, 2))).mean())
    total = dimension * raw[0].mean(axis=(1, 2))
    if (not np.allclose(rho, total / (total + normalizer), rtol=0, atol=1e-12) or
            not np.allclose(physical, allocate(raw[0], dimension), rtol=0, atol=1e-12) or
            any(not np.allclose(random[seed], allocate(raw[seed + 1], dimension),
                                rtol=0, atol=1e-12) for seed in (0, 1, 2))):
        raise ValueError("V45 intensity or physical pi does not replay")
    for seed in (0, 1, 2):
        dominant = np.interp(random[seed, :, 0],
                             np.sort(old_pi[seed + 1, :, 0]),
                             np.sort(old_pi[0, :, 0]))
        expected = np.stack((dominant, 1 - dominant), axis=1)
        if not np.allclose(quantile[seed], expected, rtol=0, atol=1e-12):
            raise ValueError("V45 frozen-source quantile map does not replay")
    expected_states = np.empty_like(states)
    expected_states[:, retained] = z_reduced[indices]
    expected_states[:, removed] = fixed
    if not np.array_equal(expected_states, states):
        raise ValueError("V45 physical states differ from source dataset")
    physics = make_system("ieee118_acpf")
    latent = np.random.default_rng(config["direction_seed"]).normal(size=(256, 8, dimension))
    hutch = np.random.default_rng(config["hutchinson_seed"]).choice(
        [-1., 1.], size=(256, 1024, dimension))
    spots = 0
    max_error = 0.0
    for projector_index, projector in enumerate(projectors):
        for center_index in (0, 127, 255):
            center = centers[center_index]
            state = states[center_index]
            physical_residual = np.linalg.norm(physics.residual(state, center))
            physical_residual /= math.sqrt(physics.state_dimension)
            if abs(physical_residual - center_residual[center_index]) > 1e-10:
                raise ValueError("V45 source physical residual does not replay")
            for direction_index in (0, 4):
                operator = projector if direction_index < 4 else np.eye(dimension) - projector
                direction = latent[center_index, direction_index] @ operator.T
                direction /= np.linalg.norm(direction)
                scores, valid = response_scores_v2(
                    physics, state, center, q_scale, z_scale, retained,
                    direction, config["scale"], hutch[center_index])
                if not valid:
                    raise ValueError("V45 response spot invalid")
                gap = float(np.max(np.abs(scores - raw[projector_index, center_index, direction_index])))
                max_error = max(max_error, gap)
                spots += 1
    if max_error > 1e-10:
        raise ValueError(f"V45 response spot error {max_error}")
    return {
        "status": "PASS_LRKZ_V45_FRESH_TRAIN_SPLIT_GEOMETRY_TARGETS",
        "centers": len(indices), "projectors": 4,
        "physical_response_spots": spots,
        "max_response_spot_abs_error": max_error,
        "prior_geometry_center_overlap": 0,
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
                      "max_spot_error": result["max_response_spot_abs_error"]}, indent=2))


if __name__ == "__main__":
    main()
