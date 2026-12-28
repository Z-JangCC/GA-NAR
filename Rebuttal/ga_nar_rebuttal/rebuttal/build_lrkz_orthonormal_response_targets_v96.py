"""Reduce direction Monte Carlo noise with complete train-only subspace bases."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rebuttal.run_abok_v19_ieee_independent_gate import response_bank as ieee_response_bank
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths
from rebuttal.run_lrkz_other_systems_gate_v50 import response_bank as other_response_bank


def subspace_basis(projector: np.ndarray, rank: int, seed: int) -> np.ndarray:
    dimension = len(projector)
    eigenvalues, vectors = np.linalg.eigh(projector)
    if (not np.allclose(eigenvalues[:dimension - rank], 0, atol=1e-8) or
            not np.allclose(eigenvalues[dimension - rank:], 1, atol=1e-8)):
        raise ValueError("projector eigenvalues are not rank-matched")
    rng = np.random.default_rng(seed)
    dominant_rotation, _ = np.linalg.qr(rng.normal(size=(rank, rank)))
    complement_rotation, _ = np.linalg.qr(rng.normal(
        size=(dimension - rank, dimension - rank)))
    dominant = vectors[:, dimension - rank:] @ dominant_rotation
    complement = vectors[:, :dimension - rank] @ complement_rotation
    basis = np.concatenate((dominant, complement), axis=1)
    if (not np.allclose(basis.T @ basis, np.eye(dimension), atol=1e-10) or
            not np.allclose(dominant @ dominant.T, projector, atol=1e-10)):
        raise ValueError("orthonormal response basis invalid")
    return basis


def allocation(scores: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    first = scores[:, :rank].sum(axis=1)
    second = scores[:, rank:].sum(axis=1)
    total = first + second
    if not np.isfinite(total).all() or np.any(total <= 0):
        raise ValueError("nonpositive response trace")
    return first / total, total


def corr(first: np.ndarray, second: np.ndarray) -> float:
    if first.std() == 0 or second.std() == 0:
        return 1.0 if np.allclose(first, second) else 0.0
    return float(np.corrcoef(first, second)[0, 1])


def build(workspace: Path, root: Path, config_path: Path,
          output: Path, system: str) -> dict:
    config = json.loads(config_path.read_text())
    training = json.loads((root / config["source_training_protocol"]).read_text())
    source = json.loads((root / training["source_training_data_protocol"]).read_text())
    if (config["protocol_id"] != "LRKZ_TRAIN_ONLY_ORTHONORMAL_RESPONSE_TRACE_TARGETS_V96" or
            config["status"] != "LOCKED_BEFORE_V96_TARGET_AND_FUTURE_HOLDOUT_OUTCOMES" or
            system not in config["systems"] or config["basis_count"] != 2 or
            config["response_scale"] != .02 or config["projectors_per_system"] != 4 or
            config["test_or_supervised_validation_targets_used"] or
            config["physical_test_inputs_queried"] or
            output.exists()):
        raise ValueError("V96 locked target protocol or output invalid")
    dataset_path, old_target_path, target_audit_path = source_paths(
        workspace, root, source, system)
    target_audit = json.loads(target_audit_path.read_text())
    if target_audit["source_hashes"]["targets"] != sha(old_target_path):
        raise ValueError("old P/R source target audit invalid")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        train_ids = data["train"].astype(int)
        val_ids = data["val"].astype(int)
        test_ids = data["test"].astype(int)
        retained = (data["retained_output_indices"].astype(int)
                    if system == "ieee118_acpf" else None)
    with np.load(old_target_path, allow_pickle=False) as bank:
        indices, centers, projectors = (bank[key] for key in
                                        ("center_indices", "centers", "projectors"))
    rank = config["rank_by_system"][system]
    n, dimension = centers.shape
    if (target_audit["rank"] != rank or projectors.shape != (4, dimension, dimension) or
            not np.array_equal(q[indices], centers) or
            not np.isin(indices, train_ids).all() or
            np.intersect1d(indices, val_ids).size or
            np.intersect1d(indices, test_ids).size):
        raise ValueError("V96 center, rank or projector source invalid")
    global_path = None
    if system == "ieee118_acpf":
        target_config = json.loads((root / "configs/lrkz_ieee_revised_gate_v34.json").read_text())
        global_path = root / target_config["source_global_bank"]
        with np.load(global_path, allow_pickle=False) as global_bank:
            if (not np.array_equal(global_bank["center_indices"], indices) or
                    not np.array_equal(global_bank["centers"], centers)):
                raise ValueError("IEEE complete train-center states do not match")
            states = global_bank["states"]
    else:
        states = z[indices]
    hutch = np.random.default_rng(config["hutch_seed_by_system"][system]).choice(
        [-1., 1.], size=(n, config["hutch_probes_by_system"][system], dimension))
    midpoint = hutch.shape[1] // 2
    basis_scores = np.empty((4, 2, n, dimension))
    hutch_left = np.empty_like(basis_scores)
    hutch_right = np.empty_like(basis_scores)
    bases = np.empty((4, 2, dimension, dimension))
    wall_times = np.empty((4, 2))
    started = time.perf_counter()
    for projector_index, projector in enumerate(projectors):
        for basis_index in range(2):
            basis = subspace_basis(
                projector, rank,
                config["basis_seed"] + 100 * projector_index + basis_index)
            bases[projector_index, basis_index] = basis
            directions = np.broadcast_to(basis.T, (n, dimension, dimension))
            if system == "ieee118_acpf":
                raw, valid, wall = ieee_response_bank(
                    centers, states, q_scale, z_scale, retained, directions,
                    hutch, config["response_scale"], config["workers"],
                    config["chunk_size"])
            else:
                raw, valid, wall = other_response_bank(
                    system, centers, states, q_scale, z_scale, directions,
                    hutch, config["response_scale"], config["workers"],
                    config["chunk_size"])
            if not valid.all() or not np.isfinite(raw).all():
                raise ValueError(f"V96 invalid direction responses: {system}/{projector_index}/{basis_index}")
            basis_scores[projector_index, basis_index] = raw.mean(axis=-1)
            hutch_left[projector_index, basis_index] = raw[:, :, :midpoint].mean(axis=-1)
            hutch_right[projector_index, basis_index] = raw[:, :, midpoint:].mean(axis=-1)
            wall_times[projector_index, basis_index] = wall
            print(f"V96 {system} projector={projector_index} basis={basis_index} "
                  f"wall={wall:.1f}s", flush=True)
    pi_bases = np.empty((4, 2, n, 2))
    rows = []
    totals = []
    for projector_index in range(4):
        pi_halves = []
        for basis_index in range(2):
            fraction, total = allocation(basis_scores[projector_index, basis_index], rank)
            pi_bases[projector_index, basis_index, :, 0] = fraction
            pi_bases[projector_index, basis_index, :, 1] = 1 - fraction
            pi_halves.append(fraction)
            totals.append(total)
        left_fraction, _ = allocation(hutch_left[projector_index].mean(axis=0), rank)
        right_fraction, _ = allocation(hutch_right[projector_index].mean(axis=0), rank)
        rows.append({"projector_index": projector_index,
                     "basis_split_correlation": corr(pi_halves[0], pi_halves[1]),
                     "basis_split_rmse": float(np.mean((pi_halves[0] - pi_halves[1]) ** 2) ** .5),
                     "hutch_split_correlation": corr(left_fraction, right_fraction),
                     "hutch_split_rmse": float(np.mean((left_fraction - right_fraction) ** 2) ** .5),
                     "pi_mean": float(pi_bases[projector_index, :, :, 0].mean()),
                     "pi_between_center_sd": float(pi_bases[projector_index, :, :, 0].mean(axis=0).std(ddof=1))})
    pi = pi_bases.mean(axis=1)
    total = np.mean(totals, axis=0)
    rho = total / (total + total.mean())
    passes = all(row["basis_split_correlation"] >=
                 config["gate_basis_split_correlation_min"] and
                 row["hutch_split_correlation"] >=
                 config["gate_hutch_split_correlation_min"] for row in rows)
    output.mkdir(parents=True)
    target_path = output / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        projectors=projectors, pi=pi, rho=rho,
                        orthonormal_bases=bases, basis_scores=basis_scores,
                        hutch_left_scores=hutch_left,
                        hutch_right_scores=hutch_right)
    report = {"status": "LRKZ_V96_ORTHONORMAL_TRAIN_TARGETS_BUILT",
              "system": system, "center_count": n, "dimension": dimension,
              "rank": rank, "basis_count": 2,
              "hutch_probes": hutch.shape[1], "response_scale": .02,
              "projector_rows": rows, "target_reliability_gate_pass": passes,
              "all_direction_responses_valid": True,
              "test_or_supervised_validation_targets_used": False,
              "wall_times": wall_times.tolist(),
              "total_wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "old_target_bank": sha(old_target_path),
                                "old_target_verification": sha(target_audit_path),
                                "complete_ieee_states": sha(global_path) if global_path else None,
                                "targets": sha(target_path),
                                "builder": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out", "system"):
        parser.add_argument("--" + name, type=Path if name != "system" else str,
                            required=True)
    args = parser.parse_args()
    result = build(args.workspace.resolve(), args.root.resolve(),
                   args.config.resolve(), args.out.resolve(), args.system)
    print(json.dumps({"status": result["status"],
                      "system": result["system"],
                      "target_reliability_gate_pass":
                          result["target_reliability_gate_pass"]}, indent=2))


if __name__ == "__main__":
    main()
