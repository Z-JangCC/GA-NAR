"""Verify the measured full Heat geometry bank and its train-only lineage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system
from rebuttal.measure_e05_heat_geometry import sha


def verify(workspace: Path, root: Path, output: Path) -> dict:
    workspace, root, output = workspace.resolve(), root.resolve(), output.resolve()
    config_path = root / "configs/e05_heat_geometry_cost_v2.json"
    config = json.loads(config_path.read_text())
    cost_root = root / config["output"]
    cost_path = cost_root / "cost_summary.json"
    meta_path = cost_root / "nonlinear_heat_fem/geometry.json"
    bank_path = cost_root / "nonlinear_heat_fem/geometry.npz"
    dataset_path = workspace / config["dataset"]
    cost = json.loads(cost_path.read_text())
    meta = json.loads(meta_path.read_text())
    reference_path = workspace / config["reference_geometry_meta"]
    reference = json.loads(reference_path.read_text())
    projector_diff = float(np.max(np.abs(np.asarray(meta["projector"]) -
                                         np.asarray(reference["projector"]))))
    if (cost["status"] != "E05_HEAT_FRESH_GEOMETRY_COST_V2_MEASURED" or
            cost["geometry_status"] != "resolved" or meta["status"] != "resolved" or
            cost["centers"] != 512 or cost["score_responses"] != 16384 or
            cost["allocation_responses"] != 4096 or
            cost["nominal_continuation_solver_calls"] != 163840 or
            cost["test_used_for_budget_selection"] or
            cost["source_hashes"]["config"] != sha(config_path) or
            cost["source_hashes"]["dataset"] != sha(dataset_path) or
            cost["source_hashes"]["geometry_meta"] != sha(meta_path) or
            cost["source_hashes"]["geometry_bank"] != sha(bank_path) or
            cost["source_hashes"]["protocol"] != sha(workspace / "protocol.yaml") or
            meta["protocol_hash"] != cost["source_hashes"]["protocol"] or
            meta["protocol_hash"] != reference["protocol_hash"] or
            meta["rank"] != reference["rank"] or
            meta["h_rho"] != reference["h_rho"] or
            projector_diff > 1e-8 or
            cost["source_hashes"]["builder_code"] != sha(workspace / "ganar/nrgd/build_geometry.py") or
            cost["source_hashes"]["recording_code"] != sha(root / "rebuttal/measure_e05_heat_geometry.py")):
        raise ValueError("Heat fresh geometry cost source or count is invalid")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, q, z = data["train"].astype(int), data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
    keys = [hashlib.sha256(f"{meta['protocol_hash']}|nonlinear_heat_fem|{int(i)}|geometry_order".encode()).hexdigest()
            for i in train]
    expected_ids = train[np.argsort(keys)[:512]]
    with np.load(bank_path, allow_pickle=False) as saved:
        centers, states = saved["centers"], saved["states"]
        scores, valid = saved["scores"], saved["valid"]
        allocation = saved["raw_allocation"]
        directions, hutch = saved["directions"], saved["hutchinson"]
    if (centers.shape != (512, 16) or states.shape != (512, 529) or
            scores.shape != (512, 4, 8) or valid.shape != scores.shape or
            allocation.shape != (512, 8, 8) or not valid.all() or
            not np.array_equal(centers, q[expected_ids]) or
            not np.array_equal(states, z[expected_ids]) or
            not np.isfinite(scores).all() or not np.isfinite(allocation).all()):
        raise ValueError("Heat fresh geometry bank differs from train-only source")
    with threadpool_limits(limits=1):
        physical, ok = estimate_standardized_response_scores(
            make_system("nonlinear_heat_fem"), states[0], centers[0],
            q_scale, z_scale, directions[0, 0], 0.02, hutch[0])
    spot_error = abs(float(np.mean(physical)) - float(scores[0, 0, 0])) if ok else float("inf")
    if spot_error > 1e-10:
        raise ValueError("Heat geometry physical score spot check failed")
    report = {"status": "PASS_E05_HEAT_FRESH_GEOMETRY_V2_COST_AND_TRAIN_LINEAGE",
              "centers": 512, "score_responses": 16384,
              "allocation_responses": 4096,
              "fresh_geometry_wall_sec": cost["fresh_geometry_wall_sec"],
              "nominal_continuation_solver_calls": 163840,
              "selected_rank": meta["rank"], "selected_scale": meta["h_rho"],
              "reference_projector_max_abs_difference": projector_diff,
              "reference_geometry_hash_byte_identical": meta["geometry_hash"] == reference["geometry_hash"],
              "train_only_center_match": True,
              "physical_spot_abs_error": spot_error,
              "test_used": False,
              "source_hashes": {"cost_summary": sha(cost_path),
                                "geometry_meta": sha(meta_path),
                                "geometry_bank": sha(bank_path),
                                "dataset": sha(dataset_path),
                                "reference_geometry_meta": sha(reference_path),
                                "code": sha(Path(__file__))},
              "scope": "Full fresh Heat geometry cost, train-only center order and one direct physical response spot are verified. Nominal continuation counts are protocol-derived, not instrumented call counts."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace, args.root, args.out)
    print(json.dumps({"status": report["status"],
                      "fresh_geometry_wall_sec": report["fresh_geometry_wall_sec"],
                      "physical_spot_abs_error": report["physical_spot_abs_error"]}, indent=2))


if __name__ == "__main__":
    main()
