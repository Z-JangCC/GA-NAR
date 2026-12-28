"""Replay V96 P/R trace allocations and train-only source integrity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_orthonormal_response_targets_v96 import allocation, corr
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def verify(workspace: Path, root: Path, config_path: Path,
           target_root: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    training = json.loads((root / config["source_training_protocol"]).read_text())
    source = json.loads((root / training["source_training_data_protocol"]).read_text())
    rows = []
    for system in config["systems"]:
        dataset_path, old_target_path, old_verification_path = source_paths(
            workspace, root, source, system)
        target_path = target_root / system / "targets.npz"
        summary_path = target_root / system / "summary.json"
        summary = json.loads(summary_path.read_text())
        old_verification = json.loads(old_verification_path.read_text())
        with np.load(target_path, allow_pickle=False) as bank:
            indices, centers, projectors, pi, rho = (bank[key] for key in
                                                    ("center_indices", "centers",
                                                     "projectors", "pi", "rho"))
            bases = bank["orthonormal_bases"]
            scores = bank["basis_scores"]
            hutch_left = bank["hutch_left_scores"]
            hutch_right = bank["hutch_right_scores"]
        with np.load(old_target_path, allow_pickle=False) as old:
            if (not np.array_equal(indices, old["center_indices"]) or
                    not np.array_equal(centers, old["centers"]) or
                    not np.array_equal(projectors, old["projectors"])):
                raise ValueError(f"V96 center/projector contrast changed: {system}")
        with np.load(dataset_path, allow_pickle=False) as data:
            if (not np.array_equal(centers, data["q"][indices]) or
                    not np.isin(indices, data["train"]).all() or
                    np.intersect1d(indices, data["val"]).size or
                    np.intersect1d(indices, data["test"]).size):
                raise ValueError(f"V96 train-only centers invalid: {system}")
        n, dimension = centers.shape
        rank = config["rank_by_system"][system]
        if (summary["status"] != "LRKZ_V96_ORTHONORMAL_TRAIN_TARGETS_BUILT" or
                summary["source_hashes"]["config"] != sha(config_path) or
                summary["source_hashes"]["targets"] != sha(target_path) or
                summary["source_hashes"]["dataset"] != sha(dataset_path) or
                summary["source_hashes"]["old_target_bank"] != sha(old_target_path) or
                old_verification["source_hashes"]["targets"] != sha(old_target_path) or
                summary["rank"] != rank or summary["center_count"] != n or
                summary["dimension"] != dimension or
                scores.shape != (4, 2, n, dimension) or
                bases.shape != (4, 2, dimension, dimension) or
                pi.shape != (4, n, 2) or rho.shape != (n,) or
                not summary["all_direction_responses_valid"] or
                summary["test_or_supervised_validation_targets_used"]):
            raise ValueError(f"V96 source or shape invalid: {system}")
        pi_bases, totals = [], []
        for projector_index in range(4):
            projected_basis = []
            for basis_index in range(2):
                basis = bases[projector_index, basis_index]
                if (not np.allclose(basis.T @ basis, np.eye(dimension), atol=1e-10) or
                        not np.allclose(basis[:, :rank] @ basis[:, :rank].T,
                                        projectors[projector_index], atol=1e-10)):
                    raise ValueError(f"V96 orthonormal basis invalid: {system}")
                fraction, total = allocation(scores[projector_index, basis_index], rank)
                projected_basis.append(fraction)
                totals.append(total)
            replay = np.mean(projected_basis, axis=0)
            if not np.allclose(pi[projector_index, :, 0], replay, atol=1e-12):
                raise ValueError(f"V96 allocation replay failed: {system}")
            pi_bases.append(projected_basis)
            row = summary["projector_rows"][projector_index]
            h_left, _ = allocation(hutch_left[projector_index].mean(axis=0), rank)
            h_right, _ = allocation(hutch_right[projector_index].mean(axis=0), rank)
            if (abs(corr(*projected_basis) - row["basis_split_correlation"]) > 1e-12 or
                    abs(corr(h_left, h_right) - row["hutch_split_correlation"]) > 1e-12):
                raise ValueError(f"V96 reliability replay failed: {system}")
            rows.append({"system": system, "projector_index": projector_index,
                         "rank": rank, "basis_split_correlation": row["basis_split_correlation"],
                         "hutch_split_correlation": row["hutch_split_correlation"],
                         "target_pi_sd": row["pi_between_center_sd"]})
        total = np.mean(totals, axis=0)
        if (not np.allclose(rho, total / (total + total.mean()), atol=1e-12) or
                not np.allclose(pi.sum(axis=-1), 1, atol=1e-12)):
            raise ValueError(f"V96 intensity or allocation normalization invalid: {system}")
    passes = all(row["basis_split_correlation"] >=
                 config["gate_basis_split_correlation_min"] and
                 row["hutch_split_correlation"] >=
                 config["gate_hutch_split_correlation_min"] for row in rows)
    result = {"status": ("PASS_LRKZ_V96_THREE_SYSTEM_ORTHONORMAL_TARGET_REPLAY"
                         if passes else "FAIL_LRKZ_V96_TARGET_RELIABILITY_GATE"),
              "systems": len(config["systems"]), "projectors": len(rows),
              "target_reliability_gate_pass": passes,
              "test_or_supervised_validation_targets_used": False,
              "rows": rows,
              "source_hashes": {"config": sha(config_path),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "targets", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve(),
                    args.config.resolve(), args.targets.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"],
                      "target_reliability_gate_pass": result["target_reliability_gate_pass"],
                      "projectors": result["projectors"]}, indent=2))


if __name__ == "__main__":
    main()
