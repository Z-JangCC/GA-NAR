"""Independent replay of V51 passed-gate Heat physical/random allocation targets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system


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


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_heat_revised_gate_targets_v51.json"
    targets_path = root / "rebuttal_runs/LRKZ_HEAT_REVISED_TARGETS_V51/targets.npz"
    summary_path = targets_path.with_name("summary.json")
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_V51_HEAT_PASSED_REVISED_GATE_MATCHED_TARGETS" or
            summary["center_count"] != 512 or summary["rank"] != 3 or
            summary["projectors"] != 4 or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["targets"] != sha(targets_path) or
            not summary["train_only"] or summary["test_or_validation_targets_used"] or
            not summary["revised_source_numeric_gate_pass"] or
            summary["original_appendix_j_certified"]):
        raise ValueError("V51 Heat target summary invalid")
    gate_path = root / config["source_gate_summary"]
    global_path = root / config["source_global_bank"]
    local_path = root / config["source_allocation_bank"]
    gate_verification_path = root / "audits/lrkz_other_systems_gate_v50_verification.json"
    source_paths = {
        "gate_summary": gate_path, "gate_verification": gate_verification_path,
        "global_bank": global_path, "allocation_bank": local_path,
    }
    dataset_path = (workspace / config["source_release"] / "data_store/processed" /
                    config["system"] / "dataset.npz")
    source_paths["dataset"] = dataset_path
    if any(summary["source_hashes"][key] != sha(path)
           for key, path in source_paths.items()):
        raise ValueError("V51 source asset hash changed")
    gate, verified = (json.loads(path.read_text()) for path in
                      (gate_path, gate_verification_path))
    if (gate["status"] != "LRKZ_V50_REVISED_NUMERIC_GATE_PASS" or
            not gate["all_numeric_pass"] or gate["rank"] != 3 or
            verified["status"] != "PASS_LRKZ_V50_TWO_SYSTEM_REVISED_GATE_BANK_REPLAYS" or
            not verified["systems"]["nonlinear_heat_fem"]["all_numeric_pass"]):
        raise ValueError("V51 revised source gate not independently passed")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    with np.load(global_path, allow_pickle=False) as bank:
        gate_indices = bank["center_indices"]
    with np.load(local_path, allow_pickle=False) as bank:
        original_hutch = bank["hutchinson"]
        original_raw = bank["raw_scores"]
        original_directions = bank["directions"]
    with np.load(targets_path, allow_pickle=False) as bank:
        ids, centers, rho, pi = (bank[key] for key in
                                 ("center_indices", "centers", "rho", "pi"))
        projectors, raw, hutch = (
            bank["projectors"], bank["raw_scores"], bank["hutchinson"])
    n, dimension = centers.shape
    if (n != 512 or dimension != q.shape[1] or
            pi.shape != (4, n, 2) or raw.shape != (4, n, 8, 128) or
            projectors.shape != (4, dimension, dimension) or
            not np.array_equal(ids, gate_indices) or
            not np.array_equal(centers, q[ids]) or
            not np.isin(ids, train).all() or
            np.intersect1d(ids, val).size or np.intersect1d(ids, test).size or
            not np.array_equal(hutch, original_hutch) or
            not np.array_equal(raw[0], original_raw)):
        raise ValueError("V51 source centers, probes or physical scores changed")
    physical_projector = np.asarray(gate["projector"])
    if not np.allclose(projectors[0], physical_projector, rtol=0, atol=1e-10):
        raise ValueError("V51 physical projector differs from V50 gate")
    latent = np.random.default_rng(config["random_direction_seed"]).normal(
        size=(n, 8, dimension))
    states = z[ids]
    physics = make_system(config["system"])
    spots = 0
    max_gap = 0.0
    for projector_index, projector in enumerate(projectors):
        if (not np.allclose(projector, projector.T, rtol=0, atol=1e-10) or
                not np.allclose(projector @ projector, projector, rtol=0, atol=1e-10) or
                abs(np.trace(projector) - 3) > 1e-10):
            raise ValueError("V51 rank-matched projector invalid")
        if projector_index:
            basis, _ = np.linalg.qr(np.random.default_rng(
                config["random_projector_seeds"][projector_index - 1]).normal(
                    size=(dimension, dimension)))
            expected = basis[:, :3] @ basis[:, :3].T
            if not np.allclose(projector, expected, rtol=0, atol=1e-10):
                raise ValueError("V51 random projector seed does not replay")
        directions = np.empty_like(latent)
        for sl, operator in ((slice(0, 4), projector),
                             (slice(4, 8), np.eye(dimension) - projector)):
            directions[:, sl] = latent[:, sl] @ operator.T
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        if projector_index == 0 and not np.allclose(
                directions, original_directions, rtol=0, atol=1e-12):
            raise ValueError("V51 physical and random latent direction source differs")
        if not np.allclose(pi[projector_index],
                           allocation(raw[projector_index], 3, dimension),
                           rtol=0, atol=1e-12):
            raise ValueError("V51 pi not recomputed from its projector responses")
        for center_index in (0, n // 2, n - 1):
            for direction_index in (0, 4):
                scores, valid = estimate_standardized_response_scores(
                    physics, states[center_index], centers[center_index],
                    q_scale, z_scale, directions[center_index, direction_index],
                    config["scale"], hutch[center_index])
                if not valid:
                    raise ValueError("V51 physical spot invalid")
                gap = float(np.max(np.abs(scores - raw[projector_index, center_index, direction_index])))
                max_gap = max(max_gap, gap)
                spots += 1
    total = dimension * raw[0].mean(axis=(1, 2))
    expected_rho = total / (total + total.mean())
    if (not np.allclose(rho, expected_rho, rtol=0, atol=1e-12) or
            max_gap > 1e-10):
        raise ValueError("V51 rho or physical response spot does not replay")
    return {
        "status": "PASS_LRKZ_V51_HEAT_MATCHED_PASSED_GATE_TARGETS",
        "centers": n, "rank": 3, "projectors": 4,
        "physical_response_spots": spots,
        "max_spot_abs_error": max_gap,
        "physical_pi_dominant_sd": float(pi[0, :, 0].std(ddof=1)),
        "train_only": True, "revised_source_numeric_gate_pass": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "summary": sha(summary_path),
                          "targets": sha(targets_path),
                          "gate_verification": sha(gate_verification_path),
                          "verification_code": sha(Path(__file__))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "spots": result["physical_response_spots"],
                      "max_spot_error": result["max_spot_abs_error"]}, indent=2))


if __name__ == "__main__":
    main()
