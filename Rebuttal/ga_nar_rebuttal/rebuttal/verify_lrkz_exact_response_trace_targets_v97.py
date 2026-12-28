"""Independently replay exact train-only response traces for all reviewer arms."""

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
    training_path = root / config["source_training_protocol"]
    training = json.loads(training_path.read_text())
    source = json.loads((root / training["source_training_data_protocol"]).read_text())
    rows = []
    for system in config["systems"]:
        dataset_path, old_path, old_audit_path = source_paths(
            workspace, root, source, system)
        folder = target_root / system
        target_path, summary_path = folder / "targets.npz", folder / "summary.json"
        summary = json.loads(summary_path.read_text())
        old_audit = json.loads(old_audit_path.read_text())
        with np.load(target_path, allow_pickle=False) as bank:
            indices, centers, projectors, rho, pi = (bank[key] for key in
                ("center_indices", "centers", "projectors", "rho", "pi"))
            bases, scores = bank["orthonormal_bases"], bank["response_scores"]
        with np.load(old_path, allow_pickle=False) as old:
            if (not np.array_equal(indices, old["center_indices"]) or
                    not np.array_equal(centers, old["centers"]) or
                    not np.array_equal(projectors, old["projectors"])):
                raise ValueError(f"V97 original projector or centers changed: {system}")
        with np.load(dataset_path, allow_pickle=False) as data:
            if (not np.array_equal(centers, data["q"][indices]) or
                    not np.isin(indices, data["train"]).all() or
                    np.intersect1d(indices, data["val"]).size or
                    np.intersect1d(indices, data["test"]).size):
                raise ValueError(f"V97 train-center isolation failed: {system}")
        n, dimension = centers.shape
        rank = config["rank_by_system"][system]
        if (summary["status"] != "LRKZ_V97_EXACT_DOUBLE_TRACE_TRAIN_TARGETS_BUILT" or
                summary["source_hashes"]["config"] != sha(config_path) or
                summary["source_hashes"]["training_config"] != sha(training_path) or
                summary["source_hashes"]["dataset"] != sha(dataset_path) or
                summary["source_hashes"]["old_target_bank"] != sha(old_path) or
                summary["source_hashes"]["old_target_verification"] != sha(old_audit_path) or
                summary["source_hashes"]["targets"] != sha(target_path) or
                old_audit["source_hashes"]["targets"] != sha(old_path) or
                summary["rank"] != rank or summary["center_count"] != n or
                summary["dimension"] != dimension or
                summary["exact_hutchinson_probes"] != dimension or
                not summary["all_direction_responses_valid"] or
                summary["test_or_supervised_validation_targets_used"] or
                scores.shape != (4, 2, n, dimension) or
                bases.shape != (4, 2, dimension, dimension) or
                pi.shape != (4, n, 2) or rho.shape != (n,)):
            raise ValueError(f"V97 source or shape invalid: {system}")
        totals = []
        for projector_index in range(4):
            fractions = []
            for basis_index in range(2):
                basis = bases[projector_index, basis_index]
                if (not np.allclose(basis.T @ basis, np.eye(dimension), atol=1e-10) or
                        not np.allclose(basis[:, :rank] @ basis[:, :rank].T,
                                        projectors[projector_index], atol=1e-10)):
                    raise ValueError(f"V97 basis replay failed: {system}/{projector_index}")
                fraction, total = allocation(scores[projector_index, basis_index], rank)
                fractions.append(fraction)
                totals.append(total)
            row = summary["projector_rows"][projector_index]
            sd = float(np.mean(fractions, axis=0).std(ddof=1))
            difference = float(np.mean((fractions[0] - fractions[1]) ** 2) ** .5)
            if (not np.allclose(pi[projector_index, :, 0],
                                np.mean(fractions, axis=0), atol=1e-12) or
                    not np.allclose(pi[projector_index].sum(axis=1), 1, atol=1e-12) or
                    abs(row["basis_split_correlation"] - corr(*fractions)) > 1e-12 or
                    abs(row["basis_split_rmse"] - difference) > 1e-12 or
                    abs(row["basis_split_rmse_over_target_sd"] -
                        difference / max(sd, 1e-12)) > 1e-12):
                raise ValueError(f"V97 allocation or reliability replay failed: {system}")
            rows.append({"system": system, "projector_index": projector_index,
                         "rank": rank,
                         "basis_split_correlation": row["basis_split_correlation"],
                         "basis_split_rmse_over_target_sd":
                             row["basis_split_rmse_over_target_sd"],
                         "pi_between_center_sd": sd})
        total = np.mean(totals, axis=0)
        if not np.allclose(rho, total / (total + total.mean()), atol=1e-12):
            raise ValueError(f"V97 intensity replay failed: {system}")
    passed = all(row["basis_split_correlation"] >=
                 config["gate_basis_split_correlation_min"] and
                 row["basis_split_rmse_over_target_sd"] <=
                 config["gate_basis_split_rmse_over_target_sd_max"] for row in rows)
    result = {"status": ("PASS_LRKZ_V97_EXACT_TRAIN_TRACE_TARGET_REPLAY"
                         if passed else "FAIL_LRKZ_V97_TARGET_RELIABILITY_GATE"),
              "systems": 3, "projectors": len(rows),
              "target_reliability_gate_pass": passed,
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
