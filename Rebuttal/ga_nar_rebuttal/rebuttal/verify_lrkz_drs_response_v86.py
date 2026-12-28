"""Replay V86 physical probe targets and 360 model curvature errors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from rebuttal.evaluate_lrkz_common_grid_v80 import source_data
from rebuttal.generate_lrkz_common_grid_v80 import load_system
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def verify(workspace: Path, root: Path, summary_path: Path,
           output: Path) -> dict:
    report = json.loads(summary_path.read_text())
    config_path = root / "configs/lrkz_drs_response_metrics_v86.json"
    config = json.loads(config_path.read_text())
    v85_path = root / config["source_v85_protocol"]
    v85 = json.loads(v85_path.read_text())
    common = json.loads((root / v85["source_v80_protocol"]).read_text())
    evaluation_path = root / config["source_v85_evaluation"]
    if (report["status"] != "LRKZ_V86_PHYSICAL_DRS_RESPONSE_FIDELITY_COMPLETE" or
            report["models"] != 360 or report["settings"] != 40 or
            report["source_hashes"]["config"] != sha(config_path) or
            report["source_hashes"]["v85_evaluation"] != sha(evaluation_path) or
            not report["same_physical_projector_and_solver_targets_all_arms"] or
            report["model_selection_used_test_targets"]):
        raise ValueError("V86 complete response-fidelity matrix invalid")
    v85_rows = {(r["system"], r["activation"], r["variant"], r["seed"]): r
                for r in json.loads(evaluation_path.read_text())["rows"]}
    checked = 0
    for system in v85["systems"]:
        physics = load_system(root, common, system)
        label_path = root / "rebuttal_runs/LRKZ_FOUR_ACTIVATION_HOLDOUT_V85" / system / "labels.npz"
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        norm, projectors, _, _, _ = source_data(workspace, root, common, system)
        target_path = root / "rebuttal_runs/LRKZ_DRS_RESPONSE_PROBES_V86" / system / "targets.npz"
        manifest_path = target_path.with_name("manifest.json")
        manifest = json.loads(manifest_path.read_text())
        if (manifest["status"] != "LRKZ_V86_SHARED_PHYSICAL_DRS_PROBES_FROZEN" or
                manifest["source_hashes"]["probe_targets"] != sha(target_path)):
            raise ValueError(f"V86 probe provenance mismatch: {system}")
        with np.load(target_path, allow_pickle=False) as data:
            indices = data["indices"].astype(int)
            directions = data["directions"]
            true_curvature = data["true_curvature_std"]
            endpoint_q = data["endpoint_q"]
            endpoint_z = data["endpoint_z"]
            physical_projector = data["physical_projector"]
            h = float(data["scale"])
        if (len(indices) != 32 or
                directions.shape != (32, 2, physics.parameter_dimension) or
                true_curvature.shape != (32, 2, len(norm["z_mean"])) or
                endpoint_q.shape != (32, 2, 2, physics.parameter_dimension) or
                endpoint_z.shape != (32, 2, 2, physics.state_dimension) or
                not np.allclose(physical_projector, projectors[0], atol=1e-10, rtol=0)):
            raise ValueError(f"V86 physical probe dimensions/projector mismatch: {system}")
        complement = np.eye(physics.parameter_dimension) - physical_projector
        for j, index in enumerate(indices):
            for branch, operator in enumerate((physical_projector, complement)):
                direction = directions[j, branch]
                if (not np.allclose(operator @ direction, direction, atol=1e-8, rtol=0) or
                        abs(np.linalg.norm(direction) - 1) > 1e-10):
                    raise ValueError(f"V86 direction outside physical subspace: {system}")
                plus_q, minus_q = endpoint_q[j, branch]
                plus_z, minus_z = endpoint_z[j, branch]
                expected_shift = h * norm["q_scale"] * direction
                if (not np.allclose(plus_q, q[index] + expected_shift, atol=1e-12, rtol=0) or
                        not np.allclose(minus_q, q[index] - expected_shift, atol=1e-12, rtol=0) or
                        np.linalg.norm(physics.residual(plus_z, plus_q), ord=np.inf) > 1e-8 or
                        np.linalg.norm(physics.residual(minus_z, minus_q), ord=np.inf) > 1e-8):
                    raise ValueError(f"V86 physical endpoint invalid: {system}")
                if system == "ieee118_acpf":
                    keep = norm["retained_output_indices"].astype(int)
                    curvature = (plus_z[keep] - 2 * z[index, keep] + minus_z[keep]) / h**2
                else:
                    curvature = (plus_z - 2 * z[index] + minus_z) / h**2
                if not np.allclose(curvature / norm["z_scale"],
                                   true_curvature[j, branch], atol=1e-9, rtol=1e-9):
                    raise ValueError(f"V86 true response curvature mismatch: {system}")
        for row in (item for item in report["rows"] if item["system"] == system):
            key = system, row["activation"], row["variant"], row["seed"]
            vector_path = (summary_path.parent / system / row["activation"] /
                           row["variant"] / str(row["seed"]) / "curvature.npz")
            v85_row = v85_rows[key]
            if (row["probe_sha256"] != sha(target_path) or
                    row["curvature_vector_sha256"] != sha(vector_path) or
                    row["checkpoint_sha256"] != v85_row["checkpoint_sha256"]):
                raise ValueError(f"V86 model/target vector changed: {key}")
            with np.load(vector_path, allow_pickle=False) as data:
                predicted = data["predicted_curvature_std"]
                archived_true = data["true_curvature_std"]
                saved_indices = data["indices"]
            if (not np.array_equal(saved_indices, indices) or
                    not np.array_equal(archived_true, true_curvature) or
                    predicted.shape != true_curvature.shape):
                raise ValueError(f"V86 curvature array mismatch: {key}")
            error = predicted - true_curvature
            drs = float(np.sqrt(np.mean(error[:, 0]**2)))
            other = float(np.sqrt(np.mean(error[:, 1]**2)))
            if (abs(drs - row["drs_curvature_rmse"]) > 1e-12 or
                    abs(other - row["complement_curvature_rmse"]) > 1e-12):
                raise ValueError(f"V86 curvature error mismatch: {key}")
            checked += 1
    if checked != 360:
        raise ValueError("V86 missing model scores")
    result = {"status": "PASS_LRKZ_V86_360_PHYSICAL_DRS_RESPONSE_REPLAYS",
              "systems": 10, "settings": 40, "models": checked,
              "source_hashes": {"evaluation": sha(summary_path),
                                "config": sha(config_path),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "summary", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve(),
                    args.summary.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "models": result["models"]}, indent=2))


if __name__ == "__main__":
    main()
