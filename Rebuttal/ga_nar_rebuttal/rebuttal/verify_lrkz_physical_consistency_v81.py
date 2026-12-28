"""Replay V81 residual tails and tangent defects from saved vectors."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from rebuttal.generate_lrkz_common_grid_v80 import load_system
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def verify(root: Path, summary_path: Path, output: Path) -> dict:
    report = json.loads(summary_path.read_text())
    config_path = root / "configs/lrkz_physical_consistency_v81.json"
    config = json.loads(config_path.read_text())
    common = json.loads((root / config["source_protocol"]).read_text())
    evaluation_path = root / config["source_evaluation"]
    if (report["status"] != "LRKZ_V81_TEN_SYSTEM_PHYSICAL_CONSISTENCY_COMPLETE" or
            report["models"] != 180 or report["settings"] != 20 or
            report["source_hashes"]["config"] != sha(config_path) or
            report["source_hashes"]["v80_evaluation"] != sha(evaluation_path) or
            not report["same_probe_indices_and_directions_all_arms"] or
            report["model_selection_used_test_labels"]):
        raise ValueError("V81 complete physical-metric source invalid")
    source = json.loads(evaluation_path.read_text())
    prediction_lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
                         for row in source["rows"]}
    checked = 0
    for system_name in common["systems"]:
        physics = load_system(root, common, system_name)
        label_path = root / "rebuttal_runs/LRKZ_TEN_SYSTEM_HOLDOUT_V80" / system_name / "labels.npz"
        with np.load(label_path, allow_pickle=False) as labels:
            q = labels["q"]
        probe_path = summary_path.parent / system_name / "tangent_probes.npz"
        probe_record = next(row for row in report["probes"] if row["system"] == system_name)
        if probe_record["probe_sha256"] != sha(probe_path):
            raise ValueError(f"V81 common probes changed: {system_name}")
        with np.load(probe_path, allow_pickle=False) as probe:
            indices, directions = probe["indices"], probe["directions"]
        if (len(indices) != config["tangent_test_inputs_per_system"] or
                directions.shape != (len(indices), physics.parameter_dimension) or
                not np.allclose(np.linalg.norm(directions, axis=1), 1,
                                atol=1e-12, rtol=0)):
            raise ValueError(f"V81 common probes invalid: {system_name}")
        for row in (item for item in report["rows"] if item["system"] == system_name):
            key = system_name, row["activation"], row["variant"], row["seed"]
            prediction_row = prediction_lookup[key]
            prediction_path = (evaluation_path.parent / system_name / row["activation"] /
                               row["variant"] / str(row["seed"]) / "predictions.npz")
            tangent_path = (summary_path.parent / system_name / row["activation"] /
                            row["variant"] / str(row["seed"]) / "tangent.npz")
            if (row["prediction_vector_sha256"] != sha(prediction_path) or
                    row["tangent_vector_sha256"] != sha(tangent_path) or
                    row["probe_sha256"] != sha(probe_path) or
                    row["checkpoint_sha256"] != prediction_row["checkpoint_sha256"]):
                raise ValueError(f"V81 metric vector provenance mismatch: {key}")
            with np.load(prediction_path, allow_pickle=False) as prediction:
                physical = prediction["physical_prediction"]
                residual = prediction["physical_residuals"]
            with np.load(tangent_path, allow_pickle=False) as tangent_file:
                saved_indices = tangent_file["indices"]
                saved_directions = tangent_file["directions"]
                saved_defects = tangent_file["tangent_defects"]
                dy, dq = tangent_file["dy"], tangent_file["dq"]
            if (not np.array_equal(saved_indices, indices) or
                    not np.array_equal(saved_directions, directions) or
                    dy.shape != (len(indices), physics.state_dimension) or
                    dq.shape != directions.shape):
                raise ValueError(f"V81 tangent probe/shape mismatch: {key}")
            h = config["residual_directional_derivative_step"]
            defects = []
            for j, index in enumerate(indices):
                state, parameter = physical[index], q[index]
                fy = (physics.residual(state + h * dy[j], parameter) -
                      physics.residual(state - h * dy[j], parameter)) / (2 * h)
                fq = (physics.residual(state, parameter + h * dq[j]) -
                      physics.residual(state, parameter - h * dq[j])) / (2 * h)
                defects.append(np.linalg.norm(fy + fq) /
                               (np.linalg.norm(fy) + np.linalg.norm(fq) + 1e-12))
            defects = np.asarray(defects)
            tail_count = math.ceil(config["worst_decile_fraction"] * len(residual))
            if (not np.allclose(defects, saved_defects, atol=1e-10, rtol=1e-10) or
                    abs(float(residual.mean()) - row["mean_residual"]) > 1e-12 or
                    abs(float(np.quantile(residual, .95)) - row["residual_p95"]) > 1e-12 or
                    abs(float(np.sort(residual)[-tail_count:].mean()) -
                        row["residual_worst_decile_mean"]) > 1e-12 or
                    abs(float(defects.mean()) - row["tangent_defect_mean"]) > 1e-12):
                raise ValueError(f"V81 physical metrics do not replay: {key}")
            checked += 1
    if checked != 180:
        raise ValueError("V81 missing model metrics")
    verification = {"status": "PASS_LRKZ_V81_180_RESIDUAL_TAIL_AND_TANGENT_REPLAYS",
                    "systems": 10, "models": checked,
                    "source_hashes": {"evaluation": sha(summary_path),
                                      "config": sha(config_path),
                                      "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(verification, indent=2) + "\n")
    return verification


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "summary", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root.resolve(), args.summary.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "models": report["models"]}, indent=2))


if __name__ == "__main__":
    main()
