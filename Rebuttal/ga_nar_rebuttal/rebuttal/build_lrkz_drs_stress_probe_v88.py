"""Freeze physical DRS/complement endpoint probes on the new V89 holdout."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_drs_probe_v86 import normalized, solve_endpoint
from rebuttal.evaluate_lrkz_common_grid_v80 import source_data
from rebuttal.generate_lrkz_common_grid_v80 import load_system, source_family
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def build(workspace: Path, root: Path, config_path: Path,
          output: Path, system: str) -> dict:
    config = json.loads(config_path.read_text())
    v85 = json.loads((root / config["source_v85_protocol"]).read_text())
    common = json.loads((root / v85["source_v80_protocol"]).read_text())
    label_root = root / "rebuttal_runs/LRKZ_DRS_STRESS_HOLDOUT_V89"
    summary_path = label_root / "summary.json"
    summary = json.loads(summary_path.read_text())
    if (config["protocol_id"] != "LRKZ_DRS_ALIGNED_PHYSICAL_STRESS_V88" or
            config["status"] != "LOCKED_BEFORE_V89_TEST_LABELS_AND_STRESS_OUTCOMES" or
            system not in config["systems"] or
            summary["status"] != "LRKZ_V89_TEN_SYSTEM_FRESH_STRESS_LABELS_UNEVALUATED" or
            summary["models_frozen_before_labels"] != 360 or
            summary["source_hashes"]["config"] != sha(config_path) or
            config["probe_inputs_per_system"] != 64 or
            not config["physical_drs_projector_shared_by_all_arms"] or
            config["test_or_holdout_used_for_model_selection"]):
        raise ValueError("V88 stress probe source invalid")
    folder = output / system
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    label_path = label_root / system / "labels.npz"
    with np.load(label_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
    norm, projectors, _, _, geometry_path = source_data(
        workspace, root, common, system)
    physical_projector = projectors[0]
    complement = np.eye(q.shape[1]) - physical_projector
    physics = load_system(root, common, system)
    family = source_family(common, system)
    h = (config["original_finite_scale"] if family == "original"
         else config["extension_finite_scale"])
    system_index = config["systems"].index(system)
    order = np.random.default_rng(
        config["probe_index_seed"] + system_index).permutation(len(q))
    rng = np.random.default_rng(config["direction_seed"] + system_index)
    indices, directions, endpoint_q, endpoint_z = [], [], [], []
    skipped = 0
    for index in order:
        latent = rng.normal(size=(2, q.shape[1]))
        pair = [normalized(operator @ vector) for operator, vector in
                zip((physical_projector, complement), latent)]
        inputs, states = [], []
        try:
            for direction in pair:
                shift = h * norm["q_scale"] * direction
                qplus, qminus = q[index] + shift, q[index] - shift
                if (system == "nonlinear_heat_fem" and
                        (np.max(np.abs(qplus)) > 1 or np.max(np.abs(qminus)) > 1)):
                    raise ValueError("Heat endpoint outside prescribed input box")
                plus = solve_endpoint(system, physics, qplus, z[index])
                minus = solve_endpoint(system, physics, qminus, z[index])
                inputs.append((qplus, qminus))
                states.append((plus, minus))
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            skipped += 1
            continue
        indices.append(int(index))
        directions.append(pair)
        endpoint_q.append(inputs)
        endpoint_z.append(states)
        if len(indices) == config["probe_inputs_per_system"]:
            break
    if len(indices) != config["probe_inputs_per_system"]:
        raise ValueError(f"V88 insufficient valid stress probes: {system}")
    directions = np.asarray(directions)
    endpoint_q = np.asarray(endpoint_q)
    endpoint_z = np.asarray(endpoint_z)
    if (directions.shape != (64, 2, q.shape[1]) or
            endpoint_q.shape != (64, 2, 2, q.shape[1]) or
            endpoint_z.shape != (64, 2, 2, physics.state_dimension)):
        raise ValueError(f"V88 stress probe shapes invalid: {system}")
    folder.mkdir(parents=True)
    path = folder / "targets.npz"
    np.savez_compressed(path, indices=np.asarray(indices), directions=directions,
                        endpoint_q=endpoint_q, endpoint_z=endpoint_z,
                        physical_projector=physical_projector, scale=h)
    report = {"status": "LRKZ_V88_SHARED_PHYSICAL_DRS_STRESS_PROBES_FROZEN",
              "system": system, "family": family, "accepted_count": len(indices),
              "invalid_endpoint_candidates_skipped": skipped,
              "rank": int(round(np.trace(physical_projector))),
              "scale": h, "model_selection_used_physical_endpoints": False,
              "source_hashes": {"config": sha(config_path),
                                "v89_labels": sha(label_path),
                                "v89_summary": sha(summary_path),
                                "train_geometry": sha(geometry_path),
                                "probe_targets": sha(path),
                                "builder": sha(Path(__file__))}}
    (folder / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--system", required=True)
    args = parser.parse_args()
    report = build(args.workspace.resolve(), args.root.resolve(),
                   args.config.resolve(), args.out.resolve(), args.system)
    print(json.dumps({"status": report["status"], "system": report["system"],
                      "accepted_count": report["accepted_count"],
                      "skipped": report["invalid_endpoint_candidates_skipped"]}, indent=2))


if __name__ == "__main__":
    main()
