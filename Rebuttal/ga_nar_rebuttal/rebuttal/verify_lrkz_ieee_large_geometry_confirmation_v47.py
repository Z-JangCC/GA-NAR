"""Independent split, target and physical-response checks for V47."""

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
    config_path = root / "configs/lrkz_ieee_large_geometry_confirmation_v47.json"
    target_path = root / "rebuttal_runs/LRKZ_IEEE_LARGE_GEOMETRY_CONFIRMATION_V47/targets.npz"
    summary_path = target_path.with_name("summary.json")
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_V47_EXTERNAL_GEOMETRY_TARGETS_UNEVALUATED" or
            summary["centers"] != 256 or summary["rank"] != 4 or
            summary["projectors"] != 4 or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["targets"] != sha(target_path) or
            summary["prior_geometry_center_overlap"] or
            summary["supervised_validation_or_test_center_overlap"] or
            not summary["evaluation_only"] or summary["models_evaluated"]):
        raise ValueError("V47 target summary invalid")
    dataset_path = root / config["dataset"]
    paths = {
        "v34_targets": root / config["v34_targets"],
        "v42_targets": root / config["v42_targets"],
        "v43_targets": root / config["v43_targets"],
        "v45_targets": root / config["v45_targets"],
        "v46_targets": root / config["v46_targets"],
    }
    if summary["source_hashes"]["dataset"] != sha(dataset_path) or any(
            summary["source_hashes"][key] != sha(path) for key, path in paths.items()):
        raise ValueError("V47 source assets changed")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    prior_ids = []
    for path in paths.values():
        with np.load(path, allow_pickle=False) as old:
            prior_ids.append(old["center_indices"])
    with np.load(paths["v34_targets"], allow_pickle=False) as old:
        projectors_source, old_pi = old["projectors"], old["pi"]
    old_allocation_path = root / config["source_old_allocation_bank"]
    with np.load(old_allocation_path, allow_pickle=False) as old:
        old_raw = old["raw_scores"]
    with np.load(target_path, allow_pickle=False) as bank:
        ids, centers, states, rho = (bank[key] for key in
                                     ("center_indices", "centers", "states", "rho"))
        physical, random, quantile = (bank[key] for key in
                                      ("pi_physical", "pi_random", "pi_quantile"))
        projectors, raw, saved_residual = (
            bank["projectors"], bank["raw_scores"], bank["center_residuals"])
    dimension = q.shape[1]
    if (len(ids) != 256 or len(np.unique(ids)) != 256 or
            raw.shape != (4, 256, 8, 1024) or
            not np.array_equal(centers, q[ids]) or
            not np.array_equal(projectors, projectors_source) or
            not np.isin(ids, train).all() or
            np.intersect1d(ids, val).size or np.intersect1d(ids, test).size or
            any(np.intersect1d(ids, previous).size for previous in prior_ids) or
            saved_residual.max() > 1e-8 or not np.isfinite(raw).all()):
        raise ValueError("V47 centers, projectors or response bank invalid")
    normalizer = float((dimension * old_raw.mean(axis=(1, 2))).mean())
    total = dimension * raw[0].mean(axis=(1, 2))
    if (not np.allclose(rho, total / (total + normalizer), rtol=0, atol=1e-12) or
            not np.allclose(physical, allocation(raw[0], dimension), rtol=0, atol=1e-12) or
            any(not np.allclose(random[seed], allocation(raw[seed + 1], dimension),
                                rtol=0, atol=1e-12) for seed in (0, 1, 2))):
        raise ValueError("V47 rho/pi targets do not replay")
    for seed in (0, 1, 2):
        dominant = np.interp(random[seed, :, 0],
                             np.sort(old_pi[seed + 1, :, 0]),
                             np.sort(old_pi[0, :, 0]))
        if not np.allclose(quantile[seed],
                           np.stack((dominant, 1 - dominant), axis=1),
                           rtol=0, atol=1e-12):
            raise ValueError("V47 quantile mapping not frozen to V34 source")
    expected_states = np.empty_like(states)
    expected_states[:, retained] = z[ids]
    expected_states[:, removed] = fixed
    if not np.array_equal(expected_states, states):
        raise ValueError("V47 physical states changed")
    physics = make_system("ieee118_acpf")
    latent = np.random.default_rng(config["direction_seed"]).normal(size=(256, 8, dimension))
    hutch = np.random.default_rng(config["hutchinson_seed"]).choice(
        [-1., 1.], size=(256, 1024, dimension))
    spots = 0
    max_gap = 0.0
    for projector_index, projector in enumerate(projectors):
        for center_index in (0, 127, 255):
            state, center = states[center_index], centers[center_index]
            residual = np.linalg.norm(physics.residual(state, center))
            residual /= math.sqrt(physics.state_dimension)
            if abs(residual - saved_residual[center_index]) > 1e-10:
                raise ValueError("V47 physical state residual differs")
            for direction_index in (0, 4):
                operator = projector if direction_index < 4 else np.eye(dimension) - projector
                direction = latent[center_index, direction_index] @ operator.T
                direction /= np.linalg.norm(direction)
                scores, valid = response_scores_v2(
                    physics, state, center, q_scale, z_scale, retained,
                    direction, config["scale"], hutch[center_index])
                if not valid:
                    raise ValueError("V47 response spot invalid")
                gap = float(np.max(np.abs(scores - raw[projector_index, center_index, direction_index])))
                max_gap = max(max_gap, gap)
                spots += 1
    if max_gap > 1e-10:
        raise ValueError(f"V47 response spot mismatch: {max_gap}")
    return {
        "status": "PASS_LRKZ_V47_EXTERNAL_GEOMETRY_TARGETS",
        "centers": 256, "projectors": 4,
        "physical_response_spots": spots,
        "max_spot_abs_error": max_gap,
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
                      "max_spot_error": result["max_spot_abs_error"]}, indent=2))


if __name__ == "__main__":
    main()
