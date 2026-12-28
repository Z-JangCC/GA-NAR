"""Compute exact double-trace response allocation on train-only centers."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_orthonormal_response_targets_v96 import allocation, corr, subspace_basis
from rebuttal.run_abok_v19_ieee_independent_gate import response_bank as ieee_response_bank
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths
from rebuttal.run_lrkz_other_systems_gate_v50 import response_bank as other_response_bank


def build(workspace: Path, root: Path, config_path: Path,
          output: Path, system: str) -> dict:
    config = json.loads(config_path.read_text())
    training_path = root / config["source_training_protocol"]
    training = json.loads(training_path.read_text())
    source = json.loads((root / training["source_training_data_protocol"]).read_text())
    if (config["protocol_id"] != "LRKZ_TRAIN_ONLY_EXACT_DOUBLE_TRACE_TARGETS_V97" or
            config["status"] != "LOCKED_BEFORE_V97_TARGET_AND_FUTURE_TEST_OUTCOMES" or
            system not in config["systems"] or config["basis_count"] != 2 or
            config["response_scale"] != .02 or config["projectors_per_system"] != 4 or
            config["test_or_supervised_validation_targets_used"] or
            config["physical_test_inputs_queried"] or output.exists()):
        raise ValueError("V97 exact target protocol or output invalid")
    dataset_path, old_target_path, target_audit_path = source_paths(
        workspace, root, source, system)
    target_audit = json.loads(target_audit_path.read_text())
    if target_audit["source_hashes"]["targets"] != sha(old_target_path):
        raise ValueError("V97 source target verification mismatch")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        train_ids, val_ids, test_ids = (data[key].astype(int) for key in
                                        ("train", "val", "test"))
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
        raise ValueError("V97 center, rank or projector source invalid")
    complete_state_path = None
    if system == "ieee118_acpf":
        old_config = json.loads((root / "configs/lrkz_ieee_revised_gate_v34.json").read_text())
        complete_state_path = root / old_config["source_global_bank"]
        with np.load(complete_state_path, allow_pickle=False) as global_bank:
            if (not np.array_equal(global_bank["center_indices"], indices) or
                    not np.array_equal(global_bank["centers"], centers)):
                raise ValueError("V97 IEEE complete states do not match train centers")
            states = global_bank["states"]
    else:
        states = z[indices]
    exact_hutch = np.broadcast_to(
        np.sqrt(dimension) * np.eye(dimension),
        (n, dimension, dimension))
    if not np.allclose(exact_hutch[0].T @ exact_hutch[0] / dimension,
                       np.eye(dimension), atol=1e-12):
        raise ValueError("V97 exact Hutchinson basis invalid")
    scores = np.empty((4, 2, n, dimension))
    bases = np.empty((4, 2, dimension, dimension))
    walls = np.empty((4, 2))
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
                    exact_hutch, config["response_scale"], config["workers"],
                    config["chunk_size"])
            else:
                raw, valid, wall = other_response_bank(
                    system, centers, states, q_scale, z_scale, directions,
                    exact_hutch, config["response_scale"], config["workers"],
                    config["chunk_size"])
            if not valid.all() or not np.isfinite(raw).all():
                raise ValueError(f"V97 invalid response: {system}/{projector_index}/{basis_index}")
            scores[projector_index, basis_index] = raw.mean(axis=-1)
            walls[projector_index, basis_index] = wall
            print(f"V97 {system} projector={projector_index} basis={basis_index} "
                  f"wall={wall:.1f}s", flush=True)
    pi = np.empty((4, n, 2))
    totals = []
    rows = []
    for projector_index in range(4):
        fractions = []
        for basis_index in range(2):
            fraction, total = allocation(scores[projector_index, basis_index], rank)
            fractions.append(fraction)
            totals.append(total)
        pi[projector_index, :, 0] = np.mean(fractions, axis=0)
        pi[projector_index, :, 1] = 1 - pi[projector_index, :, 0]
        sd = float(pi[projector_index, :, 0].std(ddof=1))
        difference = float(np.mean((fractions[0] - fractions[1]) ** 2) ** .5)
        rows.append({"projector_index": projector_index,
                     "basis_split_correlation": corr(fractions[0], fractions[1]),
                     "basis_split_rmse": difference,
                     "basis_split_rmse_over_target_sd": difference / max(sd, 1e-12),
                     "pi_mean": float(pi[projector_index, :, 0].mean()),
                     "pi_between_center_sd": sd})
    total = np.mean(totals, axis=0)
    rho = total / (total + total.mean())
    passes = all(row["basis_split_correlation"] >=
                 config["gate_basis_split_correlation_min"] and
                 row["basis_split_rmse_over_target_sd"] <=
                 config["gate_basis_split_rmse_over_target_sd_max"] for row in rows)
    output.mkdir(parents=True)
    target_path = output / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        projectors=projectors, rho=rho, pi=pi,
                        orthonormal_bases=bases, response_scores=scores)
    result = {"status": "LRKZ_V97_EXACT_DOUBLE_TRACE_TRAIN_TARGETS_BUILT",
              "system": system, "center_count": n, "dimension": dimension,
              "rank": rank, "response_scale": config["response_scale"],
              "basis_count": 2, "exact_hutchinson_probes": dimension,
              "projector_rows": rows,
              "target_reliability_gate_pass": passes,
              "all_direction_responses_valid": True,
              "test_or_supervised_validation_targets_used": False,
              "wall_times": walls.tolist(),
              "total_wall_sec": time.perf_counter() - started,
              "source_hashes": {"config": sha(config_path),
                                "training_config": sha(training_path),
                                "dataset": sha(dataset_path),
                                "old_target_bank": sha(old_target_path),
                                "old_target_verification": sha(target_audit_path),
                                "complete_ieee_states": sha(complete_state_path)
                                    if complete_state_path else None,
                                "targets": sha(target_path),
                                "builder": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out", "system"):
        parser.add_argument("--" + name,
                            type=Path if name != "system" else str, required=True)
    args = parser.parse_args()
    result = build(args.workspace.resolve(), args.root.resolve(),
                   args.config.resolve(), args.out.resolve(), args.system)
    print(json.dumps({"status": result["status"],
                      "system": result["system"],
                      "target_reliability_gate_pass":
                          result["target_reliability_gate_pass"]}, indent=2))


if __name__ == "__main__":
    main()
