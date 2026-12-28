from __future__ import annotations

from dataclasses import dataclass, field
import time

import numpy as np

from ..core.protocol import FROZEN_PROTOCOL, FrozenProtocol, active_protocol
from ..core.datatypes import SensitivityEstimate
from ..ga_nrl import ModeCapacityTarget, build_local_mode_geometry, build_mode_capacity_targets, validate_capacity_target
from ..core.exceptions import BranchContinuationError, DegenerateStateCoordinateError
from ..core.random import RandomManager
from ..data.dataset_provider import DatasetProvider
from ..derivatives.finite_difference_validation import validate_implicit_jvp
from ..derivatives.implicit_jvp import implicit_solution_jvp
from ..nonlinearity.local_score import compute_local_nonlinearity
from ..sensitivity.directions import GeometryDirections, generate_geometry_directions
from ..sensitivity.directional_jacobian_variation import DirectionalVariationResult, estimate_directional_variation
from ..sensitivity.dominant_subspace import identify_dominant_subspace
from ..sensitivity.scale_selection import ScaleDiagnostics, ScaleSelectionResult, SensitivityScaleSelector
from ..sensitivity.sensitivity_matrix import build_sensitivity_matrices
from ..sensitivity.spectral_projection import project_sensitivity_spectrum
from ..systems.power_flow import ACPowerFlowSystem, ReducedStateACPowerFlowSystem
from ..systems.synthetic import SyntheticImplicitSystem


@dataclass
class BenchmarkContext:
    benchmark_name: str
    system: object
    dataset: object
    geometry_directions: GeometryDirections
    protocol: FrozenProtocol = FROZEN_PROTOCOL
    jvp_checks: list = field(default_factory=list)
    geometry_runs: list[dict] = field(default_factory=list)
    final_variation: DirectionalVariationResult | None = None
    selected_scale: float | None = None
    subspace: object | None = None
    local_nonlinearity: object | None = None
    ga_nrl_allocation: ModeCapacityTarget | None = None
    ga_nrl_diagnostics: dict = field(default_factory=dict)
    synthetic_subspace_recovery: float | None = None
    status: dict = field(default_factory=dict)


def smoke_counts() -> dict[str, int]:
    return {"prediction": 128, "sensitivity": 64, "validation": 64, "test": 128, "representation_probe": 32}


def build_context(benchmark_name: str, *, mode: str = "smoke", seed: int | None = None, protocol: FrozenProtocol | None = None) -> BenchmarkContext:
    protocol = protocol or active_protocol()
    if benchmark_name == "synthetic":
        system = SyntheticImplicitSystem()
        dataset_seed = 1234 if seed is None else seed
        counts = smoke_counts() if mode == "smoke" else None
        if mode == "formal" and protocol.geometry_pair_budget_mode == "nested_centers":
            counts = {"prediction": 8192, "sensitivity": protocol.num_geometry_centers, "validation": 1024, "test": 2048, "representation_probe": protocol.representation_probe_centers}
        provider = DatasetProvider("synthetic", system, counts=counts, seed=dataset_seed)
    elif benchmark_name == "ieee118":
        canonical = ACPowerFlowSystem()
        system = ReducedStateACPowerFlowSystem(canonical) if protocol.ieee_state_definition != "canonical_full_state" else canonical
        dataset_seed = 4321 if seed is None else seed
        # Check the frozen output definition before proposing a full dataset.
        # A zero-variance state coordinate is a protocol precondition failure;
        # it must not be hidden by an artificial standard deviation.
        pilot_rng = RandomManager(dataset_seed + 991)
        pilot_states = []
        for _ in range(8):
            loading = float(pilot_rng.uniform(0.85, 1.15, ())) * (1.0 + pilot_rng.uniform(-0.05, 0.05, (system.parameter_dimension,)))
            pilot_states.append(system.continue_to_parameter(loading))
        pilot_std = np.asarray(pilot_states, dtype=np.float64).std(axis=0)
        if np.any(pilot_std <= 1e-10):
            indices = np.flatnonzero(pilot_std <= 1e-10).tolist()
            context = BenchmarkContext(benchmark_name, system, None, None, protocol)  # type: ignore[arg-type]
            context.status["dataset"] = "FAILED_PRECONDITION"
            context.status["dataset_message"] = f"state coordinate standard deviation is degenerate at indices {indices}; frozen protocol forbids silent deletion"
            return context
        counts = smoke_counts() if mode == "smoke" else None
        if mode == "formal" and protocol.geometry_pair_budget_mode == "nested_centers":
            counts = {"prediction": 8192, "sensitivity": protocol.ieee_num_geometry_centers, "validation": 1024, "test": 2048, "representation_probe": protocol.representation_probe_centers}
        provider = DatasetProvider("ieee118", system, counts=counts, seed=dataset_seed, parallel_workers=16 if protocol.geometry_pair_budget_mode == "nested_centers" else 1)
    else:
        raise KeyError(benchmark_name)
    try:
        dataset = provider.build()
    except DegenerateStateCoordinateError as exc:
        # This is a frozen benchmark precondition failure, not a reason to
        # replace scaling or drop a state coordinate.
        context = BenchmarkContext(benchmark_name, system, None, None, protocol)  # type: ignore[arg-type]
        context.status["dataset"] = "FAILED_PRECONDITION"
        context.status["dataset_message"] = str(exc)
        return context
    num_centers = min(protocol.ieee_num_geometry_centers if benchmark_name == "ieee118" else protocol.num_geometry_centers, len(dataset.sensitivity))
    input_dimension = dataset.sensitivity.x_std.shape[1]
    directions = generate_geometry_directions(
        num_centers,
        input_dimension,
        directions_per_center=max(protocol.geometry_directions_per_center, protocol.ieee_activity_directions_per_center if benchmark_name == "ieee118" else protocol.activity_directions_per_center),
        num_rademacher_probes=protocol.num_rademacher_probes,
        seed=(2026 if benchmark_name == "synthetic" else 2027),
    )
    return BenchmarkContext(benchmark_name, system, dataset, directions, protocol)


def _parameter_from_standardized(context: BenchmarkContext, input_std: np.ndarray) -> np.ndarray:
    stats = context.dataset.standardization
    parameter = stats.q_mean.copy()
    parameter[stats.retained_q_indices] = stats.q_mean[stats.retained_q_indices] + stats.q_std[stats.retained_q_indices] * input_std
    return parameter


def run_jvp_preflight(context: BenchmarkContext) -> list:
    bundle = context.dataset
    count = min(5, len(bundle.sensitivity))
    centers = bundle.sensitivity.x_std[:count]
    center_states = bundle.sensitivity.z_phys[:count]
    center_parameters = bundle.sensitivity.q_phys[:count]
    stats = bundle.standardization
    rng = RandomManager(9090 if context.benchmark_name == "synthetic" else 9091)
    directions = rng.normal((count, centers.shape[1]))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)

    def analytic(center: np.ndarray, direction: np.ndarray) -> np.ndarray:
        index = int(np.flatnonzero(np.all(np.isclose(centers, center), axis=1))[0])
        return implicit_solution_jvp(context.system, center_states[index], center_parameters[index], direction, stats.q_std, stats.z_std, stats.retained_q_indices)

    def solve_standardized(input_std: np.ndarray) -> np.ndarray:
        parameter = _parameter_from_standardized(context, input_std)
        if context.benchmark_name == "ieee118":
            state = context.system.continue_to_parameter(parameter)
        else:
            state = context.system.solve_state(parameter)
        return (state - stats.z_mean) / stats.z_std

    checks = validate_implicit_jvp(analytic, solve_standardized, centers, directions)
    context.jvp_checks = checks
    if not all(check.passed for check in checks):
        raise RuntimeError("JVP preflight failed; formal sensitivity analysis is disabled")
    return checks


def _solve_target(context: BenchmarkContext):
    if context.benchmark_name == "ieee118":
        return lambda parameter, initial_state, center_parameter: context.system.continue_between(center_parameter, initial_state, parameter)
    return lambda parameter, initial_state, center_parameter: context.system.solve_state(parameter, initial_state=initial_state)


def _budget_analysis(context: BenchmarkContext, variation: DirectionalVariationResult, directions_per_center: int) -> dict:
    num_centers = variation.valid_pair_mask.size // directions_per_center
    directions = context.geometry_directions.unit_directions[:num_centers, :directions_per_center]
    matrices = {}
    split_matrices = {}
    half = num_centers // 2
    first_mask = np.zeros(variation.valid_pair_mask.size, dtype=bool)
    first_mask[: half * directions_per_center] = True
    second_mask = np.zeros(variation.valid_pair_mask.size, dtype=bool)
    second_mask[half * directions_per_center :] = True
    for scale, estimate in variation.sensitivity_estimates.items():
        matrices[scale] = estimate.centered_matrix
        try:
            if variation.split_matrices is not None and scale in variation.split_matrices:
                first, second = variation.split_matrices[scale]
            else:
                first = build_sensitivity_matrices(variation.energies[scale], directions, variation.valid_pair_mask & first_mask)[2]
                second = build_sensitivity_matrices(variation.energies[scale], directions, variation.valid_pair_mask & second_mask)[2]
        except ValueError:
            # A split with no valid pairs is a protocol-level reliability
            # failure, not an implementation exception to propagate.
            diagnostics = tuple(ScaleDiagnostics(float(item), float("inf"), 0.0, False) for item in sorted(variation.scales, reverse=True))
            selection = ScaleSelectionResult(None, "UNRESOLVED", diagnostics)
            result = {"variation": variation, "selection": selection, "invalid_pair_rate": variation.invalid_rate, "status": "UNRESOLVED"}
            return result
        split_matrices[scale] = (first, second)
    protocol = context.protocol
    selection = SensitivityScaleSelector(
        relative_error_threshold=protocol.reliability_relative_error,
        snr_threshold=protocol.reliability_snr,
        cosine_threshold=protocol.scale_cosine_threshold,
        adjacent_error_threshold=protocol.scale_relative_error_threshold,
    ).select(matrices, split_matrices)
    result = {"variation": variation, "selection": selection, "invalid_pair_rate": variation.invalid_rate}
    if selection.selected_scale is None or variation.invalid_rate > protocol.invalid_pair_threshold:
        result["status"] = "UNRESOLVED"
        return result
    normalized = variation.sensitivity_estimates[selection.selected_scale].normalized_matrix
    projected, projected_values, _ = project_sensitivity_spectrum(normalized)
    # Keep the full estimator rank; split halves only assess its reliability.
    subspace = identify_dominant_subspace(projected, rank_cap=protocol.rank_cap)
    half_projectors = []
    for mask in (first_mask, second_mask):
        if variation.split_matrices is not None and selection.selected_scale in variation.split_matrices:
            split_centered = variation.split_matrices[selection.selected_scale][0 if mask is first_mask else 1]
            split_normalized = split_centered + np.eye(split_centered.shape[0]) / split_centered.shape[0]
        else:
            _, split_normalized, _ = build_sensitivity_matrices(variation.energies[selection.selected_scale], directions, variation.valid_pair_mask & mask)
        split_projected, _, _ = project_sensitivity_spectrum(split_normalized)
        eigvals, eigvecs = np.linalg.eigh(split_projected)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.maximum(eigvals[order], 0.0)
        eigvals /= max(eigvals.sum(), 1e-15)
        if eigvals[subspace.rank_used - 1] <= 1e-10:
            result["status"] = "UNRESOLVED"
            result["subspace"] = subspace
            return result
        half_projectors.append(eigvecs[:, order[: subspace.rank_used]])
    q_u = float(np.linalg.norm(half_projectors[0].T @ half_projectors[1], ord="fro") ** 2 / subspace.rank_used)
    subspace = identify_dominant_subspace(projected, rank_cap=protocol.rank_cap, subspace_overlap=q_u)
    result["subspace"] = subspace
    result["q_u"] = q_u
    result["status"] = "RESOLVED" if q_u >= protocol.subspace_overlap_threshold else "UNRESOLVED"
    result["projected_eigenvalues"] = projected_values
    return result


def _slice_variation(variation: DirectionalVariationResult, pair_count: int, directions: np.ndarray) -> DirectionalVariationResult:
    """Take a prefix of a nested center population without recomputing it."""
    energies = {scale: values[:pair_count].copy() for scale, values in variation.energies.items()}
    valid = variation.valid_pair_mask[:pair_count].copy()
    estimates = {}
    direction_flat = np.asarray(directions, dtype=np.float64).reshape(pair_count, -1)
    for scale, values in energies.items():
        finite = valid & np.isfinite(values)
        if not np.any(finite):
            continue
        second = np.einsum("i,ij,ik->jk", values[finite], direction_flat[finite], direction_flat[finite]) / int(finite.sum())
        normalized = second / float(np.trace(second))
        estimates[scale] = SensitivityEstimate(
            second,
            normalized,
            normalized - np.eye(normalized.shape[0]) / normalized.shape[0],
            int(finite.sum()),
            float(1.0 - np.mean(valid)),
            variation.scales,
        )
    return DirectionalVariationResult(variation.scales, energies, valid, float(1.0 - np.mean(valid)), estimates, variation.estimator)


def run_system_sensitivity(context: BenchmarkContext) -> BenchmarkContext:
    started = time.perf_counter()
    if context.dataset is None:
        context.status.setdefault("system_sensitivity", "NOT_APPLICABLE")
        context.status.setdefault("system_sensitivity_reason", "dataset precondition failed")
        context.status.setdefault("local_nonlinearity", "NOT_APPLICABLE")
        context.status.setdefault("local_nonlinearity_reason", "dataset precondition failed")
        context.status["system_sensitivity_elapsed_seconds"] = 0.0
        return context
    run_jvp_preflight(context)
    protocol = context.protocol
    max_directions = protocol.ieee_activity_directions_per_center if context.benchmark_name == "ieee118" else protocol.activity_directions_per_center
    geometry_directions_per_center = protocol.geometry_directions_per_center
    all_centers = context.dataset.sensitivity.x_std[: context.geometry_directions.unit_directions.shape[0]]
    all_states = context.dataset.sensitivity.z_phys[: len(all_centers)]
    all_parameters = context.dataset.sensitivity.q_phys[: len(all_centers)]
    stats = context.dataset.standardization
    if protocol.geometry_pair_budget_mode == "nested_centers":
        # V17.1 keeps a fixed 8 directions/center and grows the independent
        # center population.  The final budget is exactly 8192 pairs.
        budgets = tuple(int(item) for item in (protocol.ieee_geometry_pair_budgets if context.benchmark_name == "ieee118" else protocol.geometry_pair_budgets))
        budget_specs = [(budget, geometry_directions_per_center, budget // geometry_directions_per_center) for budget in budgets]
        # Smoke datasets intentionally contain only a small prefix of the
        # formal center population.  Use that frozen prefix as one auditable
        # smoke budget instead of attempting to reshape it to a formal size.
        max_requested_centers = max(spec[2] for spec in budget_specs)
        if max_requested_centers > len(all_centers):
            smoke_budget = len(all_centers) * geometry_directions_per_center
            budget_specs = [(smoke_budget, geometry_directions_per_center, len(all_centers))]
    else:
        # Preserve the V17.0 nested-direction construction byte-for-byte for
        # compatibility with the frozen evidence package.
        budget_specs = [(len(all_centers) * dpc, dpc, len(all_centers)) for dpc in (1, 2, 4)]
    selected_variation = None
    selected_scale = None
    if protocol.geometry_pair_budget_mode == "nested_centers" and context.benchmark_name == "synthetic":
        # The nested center populations are prefixes of one immutable largest
        # run.  Compute the exact estimator once and derive the smaller gate
        # rows from prefixes, preserving the preregistered split rule.
        _, max_directions, max_centers = budget_specs[-1]
        variation = estimate_directional_variation(
            context.system,
            all_centers[:max_centers],
            all_states[:max_centers],
            all_parameters[:max_centers],
            stats.q_std,
            stats.z_std,
            stats.retained_q_indices,
            context.geometry_directions.unit_directions[:max_centers, :max_directions],
            context.geometry_directions.rademacher_probes[:max_centers, :max_directions],
            scales=protocol.geometry_scales,
            solve_target=_solve_target(context),
            estimator=protocol.ieee_geometry_estimator if context.benchmark_name == "ieee118" else protocol.geometry_estimator,
            parallel_workers=protocol.geometry_parallel_workers if context.benchmark_name == "ieee118" else 1,
        )
        for pair_budget, directions_per_center, center_count in budget_specs:
            pair_count = center_count * directions_per_center
            prefix = _slice_variation(
                variation,
                pair_count,
                context.geometry_directions.unit_directions[:center_count, :directions_per_center],
            )
            analysis = _budget_analysis(context, prefix, directions_per_center)
            analysis["num_pairs"] = int(pair_budget)
            context.geometry_runs.append(analysis)
            context.final_variation = prefix
            if analysis["status"] == "RESOLVED" and selected_scale is None:
                selected_scale = analysis["selection"].selected_scale
                context.subspace = analysis["subspace"]
                selected_variation = prefix
                # Continue through the registered nested family so every
                # budget has an auditable row; the first qualifying budget
                # remains the preregistered h* selection.
    else:
      for pair_budget, directions_per_center, center_count in budget_specs:
        if center_count > len(all_centers):
            context.geometry_runs.append({
                "variation": None,
                "selection": ScaleSelectionResult(None, "UNRESOLVED", tuple(ScaleDiagnostics(float(item), float("inf"), 0.0, False) for item in sorted(protocol.geometry_scales, reverse=True))),
                "invalid_pair_rate": 1.0,
                "num_pairs": int(pair_budget),
                "status": "UNRESOLVED",
                "reason": "insufficient frozen sensitivity centers for requested pair budget",
            })
            continue
        centers = all_centers[:center_count]
        states = all_states[:center_count]
        parameters = all_parameters[:center_count]
        try:
            variation = estimate_directional_variation(
                context.system,
                centers,
                states,
                parameters,
                stats.q_std,
                stats.z_std,
                stats.retained_q_indices,
                context.geometry_directions.unit_directions[:center_count, :directions_per_center],
                context.geometry_directions.rademacher_probes[:center_count, :directions_per_center],
                scales=protocol.geometry_scales,
                solve_target=_solve_target(context),
                estimator=protocol.ieee_geometry_estimator if context.benchmark_name == "ieee118" else protocol.geometry_estimator,
                parallel_workers=protocol.geometry_parallel_workers if context.benchmark_name == "ieee118" else 1,
            )
        except (BranchContinuationError, RuntimeError, ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
            # No usable pair at this budget; retain an explicit budget row so
            # the nested 512 -> 1024 -> 2048 evidence chain is complete.
            diagnostics = tuple(ScaleDiagnostics(float(scale), float("inf"), 0.0, False) for scale in sorted(protocol.geometry_scales, reverse=True))
            selection = ScaleSelectionResult(None, "UNRESOLVED", diagnostics)
            context.geometry_runs.append({
                "variation": None,
                "selection": selection,
                "invalid_pair_rate": 1.0,
                "num_pairs": int(pair_budget),
                "status": "UNRESOLVED",
                "reason": f"budget evaluation failed: {exc}",
            })
            # The larger nested budgets still get their preregistered chance
            # to establish reliability.
            continue
        analysis = _budget_analysis(context, variation, directions_per_center)
        analysis["num_pairs"] = int(pair_budget)
        context.geometry_runs.append(analysis)
        context.final_variation = variation
        if analysis["status"] == "RESOLVED" and selected_scale is None:
            selected_scale = analysis["selection"].selected_scale
            context.subspace = analysis["subspace"]
            selected_variation = variation
            # Do not stop at the first passing IEEE budget: all registered
            # budgets must be evaluated, while the first pass still selects h*.
    if selected_scale is None:
        context.status["system_sensitivity"] = "UNRESOLVED"
        context.status["system_sensitivity_reason"] = "no reliable h_star under frozen nested budgets"
        context.status["local_nonlinearity"] = "NOT_APPLICABLE"
        context.status["local_nonlinearity_reason"] = "no reliable h_star under frozen nested budgets"
        context.status["system_sensitivity_elapsed_seconds"] = time.perf_counter() - started
        return context
    # Activity reliability uses the benchmark-specific frozen direction count.
    # If the geometry gate resolved early, complete that independent activity
    # population before constructing the local target.
    if selected_variation is not None and selected_variation.valid_pair_mask.size != len(all_centers) * max_directions:
        selected_variation = estimate_directional_variation(
            context.system,
            all_centers,
            all_states,
            all_parameters,
            stats.q_std,
            stats.z_std,
            stats.retained_q_indices,
            context.geometry_directions.unit_directions[:, :max_directions],
            context.geometry_directions.rademacher_probes[:, :max_directions],
            scales=protocol.geometry_scales,
            solve_target=_solve_target(context),
            estimator=protocol.ieee_geometry_estimator if context.benchmark_name == "ieee118" else protocol.geometry_estimator,
            parallel_workers=protocol.geometry_parallel_workers if context.benchmark_name == "ieee118" else 1,
        )
    context.final_variation = selected_variation
    context.selected_scale = selected_scale
    # Local activity always uses the full frozen activity direction population,
    # independently of P_R.
    selected_energies = context.final_variation.energies[context.selected_scale].reshape(len(all_centers), max_directions)
    local_mask = context.final_variation.valid_pair_mask.reshape(len(all_centers), max_directions)
    context.local_nonlinearity = compute_local_nonlinearity(
        selected_energies,
        local_mask,
        reliability_threshold=protocol.activity_reliability_threshold,
    )
    context.status["system_sensitivity"] = "RESOLVED"
    context.status["local_nonlinearity"] = context.local_nonlinearity.status
    context.status["system_sensitivity_elapsed_seconds"] = time.perf_counter() - started
    if context.benchmark_name == "synthetic":
        true_basis = context.system.true_nonlinear_input_subspace(stats.q_std[stats.retained_q_indices])
        projected, _, _ = project_sensitivity_spectrum(context.final_variation.sensitivity_estimates[context.selected_scale].normalized_matrix)
        eigvals, eigvecs = np.linalg.eigh(projected)
        estimate_basis = eigvecs[:, np.argsort(eigvals)[::-1][: context.system.nonlinear_rank]]
        context.synthetic_subspace_recovery = float(np.linalg.norm(true_basis.T @ estimate_basis, ord="fro") ** 2 / context.system.nonlinear_rank)
    # Standalone GA-NRL allocation: local physical second moments -> conserved
    # mode capacities. This stage has no dependency on nonlinear experts.
    if context.subspace is not None and context.final_variation is not None:
        try:
            energies = context.final_variation.energies[context.selected_scale].reshape(len(all_centers), max_directions)
            valid_mask = context.final_variation.valid_pair_mask.reshape(len(all_centers), max_directions)
            geometry = build_local_mode_geometry(energies, context.geometry_directions.unit_directions[:, :max_directions], valid_mask, scale=float(context.selected_scale))
            context.ga_nrl_allocation = build_mode_capacity_targets(geometry, context.subspace.basis)
            context.ga_nrl_diagnostics = validate_capacity_target(context.ga_nrl_allocation)
            context.ga_nrl_diagnostics["status"] = "RESOLVED" if context.ga_nrl_diagnostics["conservation_pass"] else "UNRESOLVED"
            context.status["ga_nrl_allocation"] = context.ga_nrl_diagnostics["status"]
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            context.ga_nrl_diagnostics = {"status": "UNRESOLVED", "reason": str(exc)}
            context.status["ga_nrl_allocation"] = "UNRESOLVED"
            context.status["ga_nrl_allocation_reason"] = str(exc)
    else:
        context.status["ga_nrl_allocation"] = "NOT_APPLICABLE"
    return context
