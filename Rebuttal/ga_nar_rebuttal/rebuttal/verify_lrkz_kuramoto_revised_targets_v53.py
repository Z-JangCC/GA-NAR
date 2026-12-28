"""Replay V53 Kuramoto rank-1 physical and random response targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system
from rebuttal.verify_lrkz_heat_revised_targets_v51 import allocation, sha


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_kuramoto_revised_controls_v53.json"
    target_path = root / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_TARGETS_V53/targets.npz"
    summary_path = target_path.with_name("summary.json")
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_V53_KURAMOTO_PASSED_REVISED_GATE_MATCHED_TARGETS" or
            summary["center_count"] != 512 or summary["rank"] != 1 or
            summary["projectors"] != 4 or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["targets"] != sha(target_path) or
            not summary["train_only"] or summary["test_or_validation_targets_used"] or
            not summary["revised_source_numeric_gate_pass"] or
            summary["original_appendix_j_certified"]):
        raise ValueError("V53 Kuramoto target summary invalid")
    gate_path = root / config["source_gate_summary"]
    global_path = root / config["source_global_bank"]
    local_path = root / config["source_allocation_bank"]
    gate_verify_path = root / "audits/lrkz_other_systems_gate_v50_verification.json"
    dataset_path = (workspace / config["source_release"] / "data_store/processed" /
                    config["system"] / "dataset.npz")
    source_paths = {"dataset": dataset_path, "gate_summary": gate_path,
                    "gate_verification": gate_verify_path,
                    "global_bank": global_path, "allocation_bank": local_path}
    if any(summary["source_hashes"][key] != sha(path) for key, path in source_paths.items()):
        raise ValueError("V53 source hash changed")
    gate, verified = (json.loads(path.read_text()) for path in (gate_path, gate_verify_path))
    if (gate["status"] != "LRKZ_V50_REVISED_NUMERIC_GATE_PASS" or
            not gate["all_numeric_pass"] or gate["rank"] != 1 or
            verified["status"] != "PASS_LRKZ_V50_TWO_SYSTEM_REVISED_GATE_BANK_REPLAYS" or
            not verified["systems"]["kuramoto64"]["all_numeric_pass"]):
        raise ValueError("V53 source gate not passed")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z, q_scale, z_scale = (data[key] for key in
                                  ("q", "z", "q_scale", "z_scale"))
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    with np.load(global_path, allow_pickle=False) as bank:
        gate_indices = bank["center_indices"]
    with np.load(local_path, allow_pickle=False) as bank:
        original_hutch, original_raw, original_directions = (
            bank[key] for key in ("hutchinson", "raw_scores", "directions"))
    with np.load(target_path, allow_pickle=False) as bank:
        ids, centers, rho, pi, projectors, raw, hutch = (bank[key] for key in
            ("center_indices", "centers", "rho", "pi", "projectors", "raw_scores", "hutchinson"))
    n, dimension = centers.shape
    if (n != 512 or dimension != 63 or pi.shape != (4, n, 2) or
            raw.shape != (4, n, 8, 128) or
            projectors.shape != (4, dimension, dimension) or
            not np.array_equal(ids, gate_indices) or
            not np.array_equal(centers, q[ids]) or
            not np.isin(ids, train).all() or
            np.intersect1d(ids, val).size or np.intersect1d(ids, test).size or
            not np.array_equal(hutch, original_hutch) or
            not np.array_equal(raw[0], original_raw)):
        raise ValueError("V53 source centers, probes or scores invalid")
    if not np.allclose(projectors[0], np.asarray(gate["projector"]), rtol=0, atol=1e-10):
        raise ValueError("V53 source projector differs")
    latent = np.random.default_rng(config["random_direction_seed"]).normal(
        size=(n, 8, dimension))
    physics = make_system("kuramoto64")
    spots, max_gap = 0, 0.0
    for index, projector in enumerate(projectors):
        if (not np.allclose(projector, projector.T, rtol=0, atol=1e-10) or
                not np.allclose(projector @ projector, projector, rtol=0, atol=1e-10) or
                abs(np.trace(projector) - 1) > 1e-10):
            raise ValueError("V53 rank-matched projector invalid")
        if index:
            basis, _ = np.linalg.qr(np.random.default_rng(
                config["random_projector_seeds"][index - 1]).normal(
                    size=(dimension, dimension)))
            if not np.allclose(projector, basis[:, :1] @ basis[:, :1].T,
                               rtol=0, atol=1e-10):
                raise ValueError("V53 random projector seed mismatch")
        directions = np.empty_like(latent)
        for sl, operator in ((slice(0, 4), projector),
                             (slice(4, 8), np.eye(dimension) - projector)):
            directions[:, sl] = latent[:, sl] @ operator.T
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        if index == 0 and not np.allclose(directions, original_directions,
                                          rtol=0, atol=1e-12):
            raise ValueError("V53 physical latent directions mismatch")
        if not np.allclose(pi[index], allocation(raw[index], 1, dimension),
                           rtol=0, atol=1e-12):
            raise ValueError("V53 projector allocation target mismatch")
        for center_index in (0, n // 2, n - 1):
            for direction_index in (0, 4):
                scores, valid = estimate_standardized_response_scores(
                    physics, z[ids[center_index]], centers[center_index],
                    q_scale, z_scale, directions[center_index, direction_index],
                    .02, hutch[center_index])
                if not valid:
                    raise ValueError("V53 response spot invalid")
                gap = float(np.max(np.abs(scores - raw[index, center_index, direction_index])))
                max_gap = max(max_gap, gap)
                spots += 1
    total = dimension * raw[0].mean(axis=(1, 2))
    if (not np.allclose(rho, total / (total + total.mean()), rtol=0, atol=1e-12) or
            max_gap > 1e-10):
        raise ValueError("V53 rho or physical response spot mismatch")
    return {"status": "PASS_LRKZ_V53_KURAMOTO_MATCHED_PASSED_GATE_TARGETS",
            "centers": n, "rank": 1, "projectors": 4,
            "physical_response_spots": spots, "max_spot_abs_error": max_gap,
            "physical_pi_dominant_sd": float(pi[0, :, 0].std(ddof=1)),
            "train_only": True, "revised_source_numeric_gate_pass": True,
            "original_appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "summary": sha(summary_path),
                              "targets": sha(target_path),
                              "gate_verification": sha(gate_verify_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "spots": result["physical_response_spots"]},
                     indent=2))


if __name__ == "__main__":
    main()
