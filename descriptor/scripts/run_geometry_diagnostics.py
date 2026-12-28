"""Full NRGD response-geometry diagnostics and intermediate-artifact export.

The formal allocation run keeps compact summaries. This companion command
exports pair-level energies, local B_i matrices, global spectra, allocation
fields, and a selected-center subset of complete D_ik^h matrices for paper
figures and later audits.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))

from implicit_surrogate.core.protocol import REFROZEN_PROTOCOL
from implicit_surrogate.derivatives.implicit_jvp import implicit_solution_jacobian
from implicit_surrogate.ga_nrl import build_local_mode_geometry, build_mode_capacity_targets, validate_capacity_target
from implicit_surrogate.sensitivity.directional_jacobian_variation import estimate_directional_variation
from implicit_surrogate.sensitivity.directions import generate_geometry_directions
from implicit_surrogate.sensitivity.dominant_subspace import identify_dominant_subspace
from implicit_surrogate.solvers.linear_solver import LinearSystemSolver
from implicit_surrogate.systems.power_flow import RichIEEE118PowerFlowSystem
from run_five_benchmark_experiments import BENCHMARK_BUDGETS, SPECS, _dataset, _scale_reliability


EXTENDED_SCALES = (0.00125, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08)


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value, indent=2, sort_keys=True, default=str))


def _target_for_scale(estimate, geometry, rank_cap: int, rank_floor: int):
    spectrum = 0.5 * (estimate.normalized_matrix + estimate.normalized_matrix.T)
    subspace = identify_dominant_subspace(spectrum, rank_cap=rank_cap, rank_floor=rank_floor)
    target = build_mode_capacity_targets(geometry, subspace.basis)
    return subspace, target


def _diagnostic_D(system, center_indices, centers_std, center_parameters, center_states, stats, directions, scales, solve_target):
    from implicit_surrogate.solvers.linear_solver import LinearSystemSolver
    output = {}
    for center_index in center_indices:
        for direction_index in range(min(3, directions.shape[1])):
            key = f"center_{center_index:06d}_direction_{direction_index:02d}"
            matrices = []
            center_std = centers_std[center_index]; center_parameter = center_parameters[center_index]; center_state = center_states[center_index]
            direction = directions[center_index, direction_index]
            for scale in scales:
                plus_std = center_std + scale * direction; minus_std = center_std - scale * direction
                plus_parameter = center_parameter.copy(); minus_parameter = center_parameter.copy()
                retained = stats.retained_q_indices
                plus_parameter[retained] += stats.q_std[retained] * (plus_std - center_std)
                minus_parameter[retained] += stats.q_std[retained] * (minus_std - center_std)
                plus_state = solve_target(plus_parameter, center_state, center_parameter)
                minus_state = solve_target(minus_parameter, center_state, center_parameter)
                plus_factor = LinearSystemSolver(system.state_jacobian(plus_state, plus_parameter)); minus_factor = LinearSystemSolver(system.state_jacobian(minus_state, minus_parameter))
                plus_j = implicit_solution_jacobian(system, plus_state, plus_parameter, stats.q_std, stats.z_std, retained, factorization=plus_factor)
                minus_j = implicit_solution_jacobian(system, minus_state, minus_parameter, stats.q_std, stats.z_std, retained, factorization=minus_factor)
                matrices.append((plus_j - minus_j) / (2.0 * scale))
            output[key] = np.stack(matrices, axis=0)
    return output


def run_one(name: str, output_root: Path, *, seed_offset: int = 0) -> dict:
    budget = BENCHMARK_BUDGETS[name]; centers = budget["centers"]; directions_per_center = budget["directions"]
    system = SPECS[name][0](); stats, centers_std, center_parameters, center_states = _dataset(system, SPECS[name][1], centers=centers, seed_offset=seed_offset)
    directions = generate_geometry_directions(centers, system.parameter_dimension, directions_per_center=directions_per_center, num_rademacher_probes=0, seed=7000 + SPECS[name][1])
    solve_target = (lambda parameter, initial_state, center_parameter: system.continue_between(center_parameter, initial_state, parameter)) if name == "ieee118_rich" else (lambda parameter, initial_state, center_parameter: system.solve_state(parameter, initial_state=initial_state))
    variation = estimate_directional_variation(system, centers_std, center_states, center_parameters, stats.q_std, stats.z_std, stats.retained_q_indices, directions.unit_directions, directions.rademacher_probes, scales=EXTENDED_SCALES, solve_target=solve_target, estimator="full_jacobian_matrix", parallel_workers=4 if name == "ieee118_rich" else 1)
    root = output_root / "geometry_artifacts" / name; root.mkdir(parents=True, exist_ok=True)
    energy_matrix = np.stack([variation.energies[scale] for scale in EXTENDED_SCALES], axis=1).reshape(centers, directions_per_center, len(EXTENDED_SCALES))
    np.savez_compressed(root / "pair_level_metrics.npz", energies=energy_matrix, valid_pair_mask=variation.valid_pair_mask.reshape(centers, directions_per_center), centers_std=centers_std, directions=directions.unit_directions, scales=np.asarray(EXTENDED_SCALES), sample_ids=np.arange(centers))
    selected_scale = 0.02; local_by_scale = {}; global_by_scale = {}; allocation_by_scale = {}; stability_rows = []
    selected_target = None; selected_subspace = None
    for scale in EXTENDED_SCALES:
        energy = variation.energies[scale].reshape(centers, directions_per_center); mask = variation.valid_pair_mask.reshape(centers, directions_per_center)
        geometry = build_local_mode_geometry(energy, directions.unit_directions, mask, scale=scale)
        subspace, target = _target_for_scale(variation.sensitivity_estimates[scale], geometry, budget["rank_cap"], budget["rank_floor"])
        local_by_scale[str(scale)] = geometry.matrices
        global_by_scale[str(scale)] = {"second_moment": variation.sensitivity_estimates[scale].second_moment, "normalized_matrix": variation.sensitivity_estimates[scale].normalized_matrix, "basis": subspace.basis, "eigenvalues": subspace.eigenvalues, "r90": subspace.r90, "rank": subspace.rank_used, "captured_mass": subspace.captured_mass}
        allocation_by_scale[str(scale)] = {"mode_strengths": target.mode_strengths, "complement_strength": target.complement_strength, "total_strength": target.total_strength, "total_capacity": target.total_capacity, "mode_fractions": target.mode_fractions, "weights": target.weights, "valid_centers": target.valid_centers}
        if scale == selected_scale: selected_target, selected_subspace = target, subspace
    for scale in EXTENDED_SCALES:
        estimate = variation.sensitivity_estimates[scale]; previous = EXTENDED_SCALES[max(0, EXTENDED_SCALES.index(scale)-1)]
        if scale == EXTENDED_SCALES[0]: matrix_error = np.nan; overlap = np.nan; allocation_drift = np.nan
        else:
            previous_matrix = variation.sensitivity_estimates[previous].normalized_matrix; matrix_error = float(np.linalg.norm(estimate.normalized_matrix - previous_matrix) / (0.5 * (np.linalg.norm(estimate.normalized_matrix) + np.linalg.norm(previous_matrix)) + 1e-12))
            basis_a = global_by_scale[str(scale)]["basis"]; basis_b = global_by_scale[str(previous)]["basis"]; common = min(basis_a.shape[1], basis_b.shape[1]); overlap = float(np.linalg.norm(basis_a[:, :common].T @ basis_b[:, :common], ord="fro") ** 2 / common)
            a = allocation_by_scale[str(scale)]["weights"]; b = allocation_by_scale[str(previous)]["weights"]; allocation_drift = float(np.mean((a[:, :min(a.shape[1], b.shape[1])] - b[:, :min(a.shape[1], b.shape[1])]) ** 2))
        stability_rows.append({"benchmark": name, "scale": scale, "invalid_pair_rate": variation.invalid_rate, "matrix_adjacent_relative_error": matrix_error, "subspace_adjacent_overlap": overlap, "allocation_adjacent_mse": allocation_drift})
    np.savez_compressed(root / "local_geometry_all_scales.npz", **{f"B_{scale}": value for scale, value in local_by_scale.items()})
    np.savez_compressed(root / "global_geometry_all_scales.npz", **{f"{scale}_second_moment": value["second_moment"] for scale, value in global_by_scale.items()}, **{f"{scale}_normalized": value["normalized_matrix"] for scale, value in global_by_scale.items()}, **{f"{scale}_basis": value["basis"] for scale, value in global_by_scale.items()}, **{f"{scale}_eigenvalues": value["eigenvalues"] for scale, value in global_by_scale.items()})
    np.savez_compressed(root / "allocation_all_scales.npz", **{f"{scale}_mode_strengths": value["mode_strengths"] for scale, value in allocation_by_scale.items()}, **{f"{scale}_complement_strength": value["complement_strength"] for scale, value in allocation_by_scale.items()}, **{f"{scale}_alpha": value["total_capacity"] for scale, value in allocation_by_scale.items()}, **{f"{scale}_weights": value["weights"] for scale, value in allocation_by_scale.items()})
    with (root / "radius_stability.csv").open("w", newline="") as handle:
        fields = list(stability_rows[0]); writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(stability_rows)
    valid_centers = selected_target.valid_centers; activity = selected_target.total_strength; order = np.argsort(activity[valid_centers]); valid_ids = np.flatnonzero(valid_centers); picks = [valid_ids[order[0]], valid_ids[order[len(order)//2]], valid_ids[order[-1]]]
    diagnostic_D = _diagnostic_D(system, picks, centers_std, center_parameters, center_states, stats, directions.unit_directions, EXTENDED_SCALES, solve_target)
    np.savez_compressed(root / "diagnostic_D_subset.npz", **diagnostic_D)
    _write_json(root / "metadata.json", {"benchmark": name, "centers": centers, "directions_per_center": directions_per_center, "scales": EXTENDED_SCALES, "selected_scale": selected_scale, "rank": selected_subspace.rank_used, "r90": selected_subspace.r90, "diagnostic_centers": [int(item) for item in picks], "protocol": "NRGD-FIVE-SYSTEMS-GEOMETRY-DIAGNOSTICS"})
    return {"benchmark": name, "centers": centers, "directions_per_center": directions_per_center, "selected_scale": selected_scale, "rank": selected_subspace.rank_used, "r90": selected_subspace.r90, "diagnostic_centers": [int(item) for item in picks]}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--output-root", default="results/ga_nrl_five"); parser.add_argument("--benchmark", choices=("all", *SPECS), default="all"); args = parser.parse_args()
    names = list(SPECS) if args.benchmark == "all" else [args.benchmark]; summaries = [run_one(name, Path(args.output_root)) for name in names]
    _write_json(Path(args.output_root) / "geometry_diagnostics_summary.json", summaries); print(json.dumps(summaries, indent=2)); return 0


if __name__ == "__main__": raise SystemExit(main())
