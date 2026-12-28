"""Independently check V42 geometry split, allocations and physical spots."""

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


def allocation(raw: np.ndarray, rank: int, dimension: int) -> np.ndarray:
    dominant = rank * raw[:, :4].mean(axis=(1, 2))
    complement = (dimension - rank) * raw[:, 4:].mean(axis=(1, 2))
    pair = np.stack((dominant, complement), axis=1)
    return pair / pair.sum(axis=1, keepdims=True)


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_descriptor_probe_v42.json"
    summary_path = root / "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_PROBE_V42/summary.json"
    target_path = summary_path.with_name("targets.npz")
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_V42_DISJOINT_TRAIN_GEOMETRY_TARGETS_UNEVALUATED" or
            summary["centers"] != 256 or summary["rank"] != 4 or
            summary["projectors"] != 4 or summary["source_center_overlap"] or
            summary["validation_or_test_center_overlap"] or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["targets"] != sha(target_path) or
            summary["probe_targets_used_for_training_or_selection"] or
            summary["original_appendix_j_certified"]):
        raise ValueError("V42 geometry-probe summary invalid")
    dataset_path = root / config["dataset"]
    source_path = root / config["source_targets"]
    quantile_path = root / config["source_quantile_targets"]
    if (summary["source_hashes"]["dataset"] != sha(dataset_path) or
            summary["source_hashes"]["source_targets"] != sha(source_path) or
            summary["source_hashes"]["quantile_targets"] != sha(quantile_path)):
        raise ValueError("V42 source assets changed")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
    with np.load(source_path, allow_pickle=False) as source:
        used_indices, train_pi = source["center_indices"], source["pi"]
        source_projectors = source["projectors"]
    with np.load(target_path, allow_pickle=False) as probe:
        indices, centers, states = (probe[key] for key in
                                    ("center_indices", "centers", "states"))
        physical_pi, random_pi, quantile_pi = (probe[key] for key in
                                                ("pi_physical", "pi_random", "pi_quantile"))
        projectors, raw, center_residual = (probe[key] for key in
                                           ("projectors", "raw_scores", "center_residuals"))
    if (not np.isin(indices, train).all() or np.intersect1d(indices, used_indices).size or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices]) or
            not np.array_equal(projectors, source_projectors) or
            raw.shape != (4, 256, 8, 1024) or
            center_residual.max() > 1e-8):
        raise ValueError("V42 probe centers, projectors or response shape invalid")
    physics = make_system("ieee118_acpf")
    residual = np.asarray([
        np.linalg.norm(physics.residual(state, parameter)) /
        math.sqrt(physics.state_dimension) for state, parameter in zip(states, centers)])
    if not np.allclose(residual, center_residual, rtol=0, atol=1e-10):
        raise ValueError("V42 stored probe physical solutions do not replay")
    if (not np.allclose(physical_pi, allocation(raw[0], 4, q.shape[1]), rtol=0, atol=1e-12) or
            any(not np.allclose(random_pi[seed], allocation(raw[seed + 1], 4, q.shape[1]),
                                rtol=0, atol=1e-12) for seed in (0, 1, 2))):
        raise ValueError("V42 physical allocation targets do not replay")
    for seed in (0, 1, 2):
        sorted_random = np.sort(train_pi[seed + 1, :, 0])
        sorted_physical = np.sort(train_pi[0, :, 0])
        dominant = np.interp(random_pi[seed, :, 0], sorted_random, sorted_physical)
        expected = np.stack((dominant, 1 - dominant), axis=1)
        if not np.allclose(quantile_pi[seed], expected, rtol=0, atol=1e-12):
            raise ValueError(f"V42 heldout train-center quantile mapping differs: {seed}")
    latent = np.random.default_rng(config["direction_seed"]).normal(size=(256, 8, q.shape[1]))
    hutch = np.random.default_rng(config["hutchinson_seed"]).choice(
        [-1., 1.], size=(256, 1024, q.shape[1]))
    max_abs_spot = 0.0
    spots = 0
    for projector_index, projector in enumerate(projectors):
        local = np.empty_like(latent)
        for sl, operator in ((slice(0, 4), projector),
                             (slice(4, 8), np.eye(q.shape[1]) - projector)):
            local[:, sl] = latent[:, sl] @ operator.T
        local /= np.linalg.norm(local, axis=-1, keepdims=True)
        for center_index in (0, 127, 255):
            for direction_index in (0, 4):
                values, valid = response_scores_v2(
                    physics, states[center_index], centers[center_index],
                    q_scale, z_scale, retained, local[center_index, direction_index],
                    config["scale"], hutch[center_index])
                if not valid:
                    raise ValueError("V42 independent physical response spot invalid")
                gap = float(np.max(np.abs(values - raw[projector_index, center_index, direction_index])))
                max_abs_spot = max(max_abs_spot, gap)
                spots += 1
    if max_abs_spot > 1e-10:
        raise ValueError(f"V42 physical response spot mismatch: {max_abs_spot}")
    return {"status": "PASS_LRKZ_V42_DISJOINT_TRAIN_GEOMETRY_PROBE",
            "centers": 256, "projectors": 4,
            "physical_response_spots": spots,
            "max_physical_response_spot_abs_error": max_abs_spot,
            "target_center_overlap": 0,
            "test_or_validation_inputs_used": False,
            "probe_targets_used_for_model_training_or_selection": False,
            "original_appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "summary": sha(summary_path),
                              "targets": sha(target_path),
                              "verification_code": sha(Path(__file__))}}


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
