"""Construct shared physical-DRS finite-scale response probes for V85."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import root as scipy_root

from ganar.solvers import solve_regular_root
from rebuttal.evaluate_lrkz_common_grid_v80 import source_data
from rebuttal.generate_lrkz_common_grid_v80 import load_system, source_family
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def normalized(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-12:
        raise ValueError("degenerate projected probe direction")
    return vector / norm


def solve_endpoint(system_name: str, physics, q: np.ndarray,
                   center_state: np.ndarray) -> np.ndarray:
    if system_name == "kuramoto64":
        answer = scipy_root(lambda state: physics.residual(state, q), center_state,
                            jac=lambda state: physics.jacobian_state(state, q),
                            method="hybr", options={"xtol": 1e-10})
        state = np.asarray(answer.x, dtype=np.float64)
    elif system_name == "ieee118_acpf":
        state = physics.reference_state().copy()
        q0 = np.ones(physics.parameter_dimension)
        for t in np.arange(.1, 1.01, .1):
            result = solve_regular_root(physics, state, q0 + t * (q - q0),
                                        max_updates=20)
            if not result.converged:
                raise RuntimeError("IEEE continuation failed")
            state = result.state
    elif system_name == "nonlinear_heat_fem":
        state = np.zeros(physics.state_dimension)
        try:
            for lam in (.25, .5, .75, 1.0):
                physics.homotopy_lambda = lam
                result = solve_regular_root(physics, state, q, max_updates=20)
                if not result.converged:
                    raise RuntimeError("Heat continuation failed")
                state = result.state
        finally:
            physics.homotopy_lambda = 1.0
    else:
        state = physics.solve_state(q)
    if (not np.isfinite(state).all() or
            np.linalg.norm(physics.residual(state, q), ord=np.inf) > 1e-8 or
            (hasattr(physics, "check_admissibility") and
             not physics.check_admissibility(state, q))):
        raise RuntimeError("physical endpoint residual failed")
    return state


def build(workspace: Path, root: Path, config_path: Path,
          output: Path, system_name: str) -> dict:
    config = json.loads(config_path.read_text())
    v85_path = root / config["source_v85_protocol"]
    v85 = json.loads(v85_path.read_text())
    common = json.loads((root / v85["source_v80_protocol"]).read_text())
    label_root = root / "rebuttal_runs/LRKZ_FOUR_ACTIVATION_HOLDOUT_V85"
    label_summary_path = label_root / "summary.json"
    labels = json.loads(label_summary_path.read_text())
    if (config["protocol_id"] != "LRKZ_DRS_DIRECTIONAL_RESPONSE_FIDELITY_V86" or
            config["status"] != "LOCKED_BEFORE_V85_TEST_LABELS_AND_V86_OUTCOMES" or
            system_name not in v85["systems"] or
            config["test_inputs_per_system"] != 32 or
            config["directions_per_input_per_subspace"] != 1 or
            not config["physical_projector_for_all_arms"] or
            not config["shared_probe_indices_and_directions_all_arms"] or
            not config["solver_probes_for_evaluation_only"] or
            config["test_or_holdout_used_for_model_selection"] or
            labels["status"] != "LRKZ_V85_TEN_SYSTEM_FRESH_FOUR_ACTIVATION_LABELS_UNEVALUATED" or
            labels["models_frozen_before_label_generation"] != 360 or
            labels["source_hashes"]["config"] != sha(v85_path)):
        raise ValueError("V86 fixed DRS probe protocol or V85 labels invalid")
    folder = output / system_name
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(folder)
    label_path = label_root / system_name / "labels.npz"
    with np.load(label_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
    norm, projectors, _, _, geometry_path = source_data(
        workspace, root, common, system_name)
    physical_projector = projectors[0]
    complement = np.eye(q.shape[1]) - physical_projector
    physics = load_system(root, common, system_name)
    family = source_family(common, system_name)
    h = (config["original_system_finite_scale"] if family == "original"
         else config["extension_system_finite_scale"])
    system_index = v85["systems"].index(system_name)
    index_order = np.random.default_rng(
        config["probe_index_seed"] + system_index).permutation(len(q))
    rng = np.random.default_rng(config["direction_seed"] + system_index)
    accepted_indices, directions, true_curvature = [], [], []
    endpoint_inputs, all_endpoint_states = [], []
    skipped = 0
    for index in index_order:
        latent = rng.normal(size=(2, q.shape[1]))
        pair = [normalized(operator @ vector) for operator, vector in
                zip((physical_projector, complement), latent)]
        endpoint_states, endpoint_q = [], []
        try:
            for direction in pair:
                shift = h * norm["q_scale"] * direction
                qplus, qminus = q[index] + shift, q[index] - shift
                if (system_name == "nonlinear_heat_fem" and
                        (np.max(np.abs(qplus)) > 1 or np.max(np.abs(qminus)) > 1)):
                    raise ValueError("Heat physical endpoint outside fixed input box")
                plus = solve_endpoint(system_name, physics, qplus, z[index])
                minus = solve_endpoint(system_name, physics, qminus, z[index])
                endpoint_q.append((qplus, qminus))
                endpoint_states.append((plus, minus))
        except (RuntimeError, ValueError, np.linalg.LinAlgError):
            skipped += 1
            continue
        curvature_pair = []
        for plus, minus in endpoint_states:
            if system_name == "ieee118_acpf":
                keep = norm["retained_output_indices"].astype(int)
                physical_curvature = (plus[keep] - 2 * z[index, keep] + minus[keep]) / h**2
            else:
                physical_curvature = (plus - 2 * z[index] + minus) / h**2
            curvature_pair.append(physical_curvature / norm["z_scale"])
        accepted_indices.append(int(index))
        directions.append(pair)
        true_curvature.append(curvature_pair)
        endpoint_inputs.append(endpoint_q)
        all_endpoint_states.append(endpoint_states)
        print(f"V86 {system_name} accepted {len(accepted_indices)}/32", flush=True)
        if len(accepted_indices) == config["test_inputs_per_system"]:
            break
    if len(accepted_indices) != config["test_inputs_per_system"]:
        raise ValueError(f"V86 insufficient valid physical probes: {system_name}")
    directions = np.asarray(directions)
    true_curvature = np.asarray(true_curvature)
    if (directions.shape != (32, 2, q.shape[1]) or
            true_curvature.shape != (32, 2, len(norm["z_mean"])) or
            not np.isfinite(true_curvature).all()):
        raise ValueError(f"V86 physical probe array invalid: {system_name}")
    folder.mkdir(parents=True)
    target_path = folder / "targets.npz"
    np.savez_compressed(target_path, indices=np.asarray(accepted_indices),
                        directions=directions, true_curvature_std=true_curvature,
                        endpoint_q=np.asarray(endpoint_inputs),
                        endpoint_z=np.asarray(all_endpoint_states),
                        scale=h, physical_projector=physical_projector)
    report = {"status": "LRKZ_V86_SHARED_PHYSICAL_DRS_PROBES_FROZEN",
              "system": system_name, "family": family,
              "accepted_count": len(accepted_indices),
              "invalid_endpoint_candidates_skipped": skipped,
              "rank": int(round(np.trace(physical_projector))),
              "scale": h,
              "true_drs_curvature_rms": float(np.sqrt(np.mean(true_curvature[:, 0]**2))),
              "true_complement_curvature_rms": float(np.sqrt(np.mean(true_curvature[:, 1]**2))),
              "physical_targets_used_for_model_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "v85_labels": sha(label_path),
                                "v85_label_summary": sha(label_summary_path),
                                "geometry": sha(geometry_path),
                                "probe_targets": sha(target_path),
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
    print(json.dumps({key: report[key] for key in
                      ("status", "system", "accepted_count",
                       "invalid_endpoint_candidates_skipped")}, indent=2))


if __name__ == "__main__":
    main()
