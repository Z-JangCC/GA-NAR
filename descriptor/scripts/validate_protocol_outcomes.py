"""Independent checks for the two apparent gate failures.

The Hutchinson comparison below is a verification-only calculation on a small
fixed subset. It never changes the frozen four-probe estimator or its formal
result.
"""

from __future__ import annotations

import numpy as np
import json
from pathlib import Path

from implicit_surrogate.core.hashing import sha256_file
from implicit_surrogate.core.random import RandomManager
from implicit_surrogate.derivatives.implicit_jvp import implicit_solution_jvp
from implicit_surrogate.pipeline.stages import build_context
from implicit_surrogate.solvers.linear_solver import LinearSystemSolver
from implicit_surrogate.sensitivity.directional_jacobian_variation import estimate_directional_variation
from implicit_surrogate.sensitivity.directions import generate_geometry_directions
from implicit_surrogate.sensitivity.sensitivity_matrix import build_sensitivity_matrices
from implicit_surrogate.systems.power_flow import ACPowerFlowSystem


def _standardized_jacobian(system, state: np.ndarray, parameter: np.ndarray, state_std: np.ndarray, input_std: np.ndarray, retained_indices: np.ndarray) -> np.ndarray:
    factorization = LinearSystemSolver(system.state_jacobian(state, parameter))
    physical_rhs = -np.asarray(system.parameter_jacobian(state, parameter), dtype=np.float64) @ np.diag(input_std[retained_indices])
    return factorization.solve(physical_rhs) / state_std[:, None]


def _explicit_hutchinson_check(context, variation, *, scale: float = 0.01, pair_count: int = 32) -> dict:
    """Compare the formal four-probe energy to a full-Jacobian reference."""
    dataset = context.dataset
    stats = dataset.standardization
    directions = context.geometry_directions.unit_directions[:, :4]
    probes = context.geometry_directions.rademacher_probes[:, :4]
    hutch_values = []
    formal_values = []
    explicit_values = []
    ratios = []
    for pair_index in range(min(pair_count, directions.shape[0] * directions.shape[1])):
        center_index, direction_index = divmod(pair_index, 4)
        center_std = dataset.sensitivity.x_std[center_index]
        center_state = dataset.sensitivity.z_phys[center_index]
        center_parameter = dataset.sensitivity.q_phys[center_index]
        direction = directions[center_index, direction_index]
        plus_parameter = center_parameter.copy()
        minus_parameter = center_parameter.copy()
        plus_parameter[stats.retained_q_indices] += stats.q_std[stats.retained_q_indices] * scale * direction
        minus_parameter[stats.retained_q_indices] -= stats.q_std[stats.retained_q_indices] * scale * direction
        plus_state = context.system.solve_state(plus_parameter, initial_state=center_state)
        minus_state = context.system.solve_state(minus_parameter, initial_state=center_state)
        plus_factor = LinearSystemSolver(context.system.state_jacobian(plus_state, plus_parameter))
        minus_factor = LinearSystemSolver(context.system.state_jacobian(minus_state, minus_parameter))
        hutch = float(np.mean([
            np.sum(((implicit_solution_jvp(context.system, plus_state, plus_parameter, probe, stats.q_std, stats.z_std, stats.retained_q_indices, factorization=plus_factor) - implicit_solution_jvp(context.system, minus_state, minus_parameter, probe, stats.q_std, stats.z_std, stats.retained_q_indices, factorization=minus_factor)) / (2.0 * scale)) ** 2)
            for probe in probes[center_index, direction_index]
        ]))
        plus_jacobian = _standardized_jacobian(context.system, plus_state, plus_parameter, stats.z_std, stats.q_std, stats.retained_q_indices)
        minus_jacobian = _standardized_jacobian(context.system, minus_state, minus_parameter, stats.z_std, stats.q_std, stats.retained_q_indices)
        exact = float(np.sum(((plus_jacobian - minus_jacobian) / (2.0 * scale)) ** 2))
        hutch_values.append(hutch)
        formal_values.append(float(variation.energies[scale][pair_index]))
        explicit_values.append(exact)
        ratios.append(hutch / exact if exact > 0 else np.nan)
    hutch_values = np.asarray(hutch_values)
    formal_values = np.asarray(formal_values)
    explicit_values = np.asarray(explicit_values)
    ratios = np.asarray(ratios)
    relative_errors = np.abs(hutch_values - explicit_values) / np.maximum(explicit_values, 1e-15)
    return {
        "scale": scale,
        "pairs_checked": int(len(hutch_values)),
        "formal_hutchinson_mean": float(hutch_values.mean()),
        "formal_recomputed_mean": float(formal_values.mean()),
        "formal_recompute_max_abs_difference": float(np.max(np.abs(hutch_values - formal_values))),
        "explicit_frobenius_mean": float(explicit_values.mean()),
        "aggregate_mean_relative_error": float(abs(hutch_values.mean() - explicit_values.mean()) / max(abs(explicit_values.mean()), 1e-15)),
        "mean_relative_error": float(relative_errors.mean()),
        "median_hutchinson_to_explicit_ratio": float(np.nanmedian(ratios)),
        "max_relative_error": float(relative_errors.max()),
    }


def _reference_power_flow_check(system: ACPowerFlowSystem) -> dict:
    """Cross-check the canonical fixed-bus equations against PYPOWER."""
    from pypower.case118 import case118
    from pypower.ppoption import ppoption
    from pypower.runpf import runpf

    parameter = 0.85 + 0.30 * RandomManager(42).uniform(0.0, 1.0, (system.parameter_dimension,))
    state = system.continue_to_parameter(parameter)
    payload = case118()
    payload["bus"] = np.asarray(payload["bus"], dtype=np.float64).copy()
    payload["bus"][system.load_bus_indices, 2] *= parameter
    payload["bus"][system.load_bus_indices, 3] *= parameter
    solved, success = runpf(payload, ppoption(VERBOSE=0, OUT_ALL=0))
    if not success:
        raise RuntimeError("PYPOWER reference case118 solve failed")
    reference_state = np.concatenate([
        np.deg2rad(solved["bus"][system.nonreference_bus_indices, 8]),
        solved["bus"][system.pq_bus_indices, 7],
    ])
    bus9_index = int(np.flatnonzero(system.bus_numbers == 9)[0])
    return {
        "parameter_seed": 42,
        "max_abs_state_difference": float(np.max(np.abs(state - reference_state))),
        "bus9_number": 9,
        "bus9_type": int(system.bus_type[bus9_index]),
        "bus9_base_demand": [float(system.case.bus[bus9_index, 2]), float(system.case.bus[bus9_index, 3])],
        "bus9_fixed_voltage_magnitude": float(system.case.bus[bus9_index, 7]),
        "bus9_state_index": int(np.flatnonzero(system.pq_bus_indices == bus9_index)[0] + len(system.nonreference_bus_indices)),
        "bus9_reference_voltage_magnitude": float(solved["bus"][bus9_index, 7]),
    }


def main() -> None:
    synthetic = build_context("synthetic", mode="formal")
    from implicit_surrogate.pipeline.stages import run_system_sensitivity
    synthetic = run_system_sensitivity(synthetic)
    variation = synthetic.final_variation
    assert variation is not None
    geometry_summary = [(run["num_pairs"], run["selection"].status) for run in synthetic.geometry_runs]
    print({"synthetic_status": synthetic.status, "geometry_runs": geometry_summary})
    hutchinson_check = _explicit_hutchinson_check(synthetic, variation)
    print({"synthetic_hutchinson_explicit_check": hutchinson_check})

    power_flow = ACPowerFlowSystem()
    rng = RandomManager(42)
    states = []
    for _ in range(8):
        states.append(power_flow.continue_to_parameter(rng.uniform(0.85, 1.15, (power_flow.parameter_dimension,))))
    state_std = np.asarray(states).std(axis=0)
    degenerate_indices = np.flatnonzero(state_std <= 1e-10).tolist()
    print({"ieee118_degenerate_state_indices": degenerate_indices, "state_dimension": power_flow.state_dimension})
    reference_check = _reference_power_flow_check(power_flow)
    print({"ieee118_reference_check": reference_check})
    # Runtime duration is useful for the console but is deliberately excluded
    # from the persisted validation evidence so its hash is reproducible.
    payload = {
        "synthetic_status": {"system_sensitivity": synthetic.status.get("system_sensitivity", "UNRESOLVED")},
        "geometry_runs": [
            {
                "num_pairs": run["num_pairs"],
                "status": run["status"],
                "invalid_pair_rate": run["invalid_pair_rate"],
                "diagnostics": [
                    {
                        "scale": item.scale,
                        "split_half_relative_error": item.split_half_relative_error,
                        "split_half_snr": item.split_half_snr,
                        "adjacent_cosine_similarity": item.adjacent_cosine_similarity,
                        "adjacent_relative_error": item.adjacent_relative_error,
                        "reliable": item.reliable,
                        "qualifies_as_parent": item.qualifies_as_parent,
                    }
                    for item in run["selection"].diagnostics
                ],
            }
            for run in synthetic.geometry_runs
        ],
        "synthetic_hutchinson_explicit_check": hutchinson_check,
        "ieee118_degenerate_state_indices": degenerate_indices,
        "ieee118_state_dimension": power_flow.state_dimension,
        "ieee118_reference_check": reference_check,
    }
    Path("results/protocol_outcome_validation.json").write_text(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
