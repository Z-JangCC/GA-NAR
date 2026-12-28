"""Independent rank, source, arithmetic and physical checks for V14 targets."""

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


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_q4_random_projector_targets_v14.json"
    summary_path = root / "rebuttal_runs/LRKZ_Q4_RANDOM_PROJECTOR_TARGETS_V14/summary.json"
    bank_path = root / "rebuttal_runs/LRKZ_Q4_RANDOM_PROJECTOR_TARGETS_V14/random_projector_targets.npz"
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_Q4_V14_RANDOM_PROJECTOR_EXACT_TARGETS_EXPLORATORY" or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["targets"] != sha(bank_path) or
            summary["test_data_used"] or summary["appendix_j_certified"] or
            summary["model_seeds"] != [0, 1, 2]):
        raise ValueError("random-projector bank summary changed")
    dataset_path = root / config["dataset"]
    physical_path = root / config["physical_targets"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z = dataset["q"], dataset["z"]
        train, val, test = (dataset[key].astype(int) for key in ("train", "val", "test"))
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained, removed = (dataset[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = dataset["fixed_output_values"]
    with np.load(physical_path, allow_pickle=False) as physical:
        physical_ids, physical_rho = physical["center_indices"], physical["rho"]
        physical_projector = physical["projector"]
    with np.load(bank_path, allow_pickle=False) as bank:
        ids, centers = bank["center_indices"], bank["centers"]
        projectors, directions = bank["projectors"], bank["directions"]
        raw, rho, pi = bank["directional_frobenius_scores"], bank["rho"], bank["pi"]
        center_residuals = bank["center_residuals"]
    if (ids.shape != (1024,) or not np.array_equal(ids, physical_ids) or
            not np.isin(ids, train).all() or np.intersect1d(ids, val).size or
            np.intersect1d(ids, test).size or not np.array_equal(centers, q[ids]) or
            projectors.shape != (3, 99, 99) or directions.shape != (3, 99, 99) or
            raw.shape != (3, 1024, 99) or pi.shape != (3, 1024, 2) or
            not np.array_equal(rho, physical_rho)):
        raise ValueError("random-projector targets lost train-only or shape binding")
    overlaps = []
    for slot, random_seed in enumerate(config["random_projector_seeds"]):
        expected_basis, _ = np.linalg.qr(np.random.default_rng(random_seed).normal(size=(99, 99)))
        expected_projector = expected_basis[:, :5] @ expected_basis[:, :5].T
        if (not np.allclose(directions[slot], expected_basis.T, rtol=0, atol=1e-12) or
                not np.allclose(projectors[slot], expected_projector, rtol=0, atol=1e-12) or
                not np.allclose(projectors[slot] @ projectors[slot], projectors[slot],
                                rtol=0, atol=1e-12) or
                abs(float(np.trace(projectors[slot])) - 5) > 1e-10):
            raise ValueError("random projector differs from locked RNG seed")
        overlaps.append(float(np.trace(projectors[slot] @ physical_projector) / 5))
    total = raw.sum(axis=2)
    expected_pi = np.stack((raw[:, :, :5].sum(axis=2) / total,
                            raw[:, :, 5:].sum(axis=2) / total), axis=-1)
    if not np.allclose(pi, expected_pi, rtol=0, atol=1e-12):
        raise ValueError("random-projector allocation does not match physical response scores")
    system = make_system("ieee118_acpf")
    probes = np.sqrt(99) * np.eye(99)
    spots = []
    for slot in range(3):
        for index in (0, 511, 1023):
            full_state = np.empty(181)
            full_state[retained] = z[ids[index]]
            full_state[removed] = fixed
            center_residual = float(np.linalg.norm(system.residual(full_state, centers[index])) /
                                    math.sqrt(system.state_dimension))
            if abs(center_residual - center_residuals[slot, index]) > 1e-11:
                raise ValueError("random-projector center state residual changed")
            for direction_id in (0, 4, 5, 98):
                scores, okay = response_scores_v2(system, full_state, centers[index],
                                                  q_scale, z_scale, retained,
                                                  directions[slot, direction_id], .02, probes)
                if not okay or abs(float(scores.mean()) - raw[slot, index, direction_id]) > 1e-10:
                    raise ValueError("random-projector physical trace spot changed")
                spots.append((slot, index, direction_id))
    return {"status": "PASS_LRKZ_Q4_V14_RANDOM_PROJECTOR_TARGETS",
            "projectors": 3, "centers_per_projector": 1024,
            "physical_spot_checks": len(spots),
            "normalized_overlap_with_physical_projector": overlaps,
            "max_relative_total_trace_difference_from_physical_basis":
                summary["max_relative_total_trace_difference_from_physical_basis"],
            "test_data_used": False, "appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "summary": sha(summary_path),
                              "bank": sha(bank_path), "dataset": sha(dataset_path),
                              "physical_targets": sha(physical_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
