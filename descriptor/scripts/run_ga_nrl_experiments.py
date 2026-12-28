"""Run the standalone GA-NRL allocation experiment."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import os
import hashlib
from pathlib import Path

import numpy as np
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from implicit_surrogate.ga_nrl import evaluate_allocation_router, fit_allocation_router, build_local_mode_geometry, build_mode_capacity_targets, validate_capacity_target
from implicit_surrogate.pipeline.stages import build_context, run_system_sensitivity
from implicit_surrogate.core.protocol import REFROZEN_PROTOCOL
from implicit_surrogate.sensitivity.directional_jacobian_variation import estimate_directional_variation
from implicit_surrogate.sensitivity.spectral_projection import project_sensitivity_spectrum
from implicit_surrogate.sensitivity.dominant_subspace import identify_dominant_subspace


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)


def _merge_results(path: Path, new_rows: list[dict], new_diagnostics: dict) -> None:
    """Update only requested benchmarks while preserving prior evidence."""
    old_rows: list[dict] = []
    if path.exists():
        with path.open(newline="") as handle:
            old_rows = list(csv.DictReader(handle))
    requested = {str(row.get("benchmark")) for row in new_rows}
    merged_rows = [row for row in old_rows if row.get("benchmark") not in requested]
    merged_rows.extend(new_rows)
    _write_csv(path, merged_rows)
    json_path = path.with_suffix(".json")
    old_diagnostics = json.loads(json_path.read_text()) if json_path.exists() else {}
    old_diagnostics.update(new_diagnostics)
    json_path.write_text(json.dumps(old_diagnostics, indent=2, sort_keys=True, default=str))


def _write_target_artifact(root: Path, benchmark: str, target, geometry, *, protocol_id: str, population: str) -> None:
    """Persist exact physical allocation targets with an auditable hash."""
    artifact_root = root / "artifacts"
    artifact_root.mkdir(parents=True, exist_ok=True)
    path = artifact_root / f"{benchmark}_allocation_target.npz"
    arrays = {
        "mode_strengths": target.mode_strengths,
        "complement_strength": target.complement_strength,
        "total_strength": target.total_strength,
        "total_capacity": target.total_capacity,
        "mode_fractions": target.mode_fractions,
        "weights": target.weights,
        "valid_centers": target.valid_centers,
        "basis": target.basis,
        # Local B_i matrices are an optional high-volume intermediate. The
        # compact formal artifact stores the sufficient allocation statistics;
        # the frozen direction and system artifacts remain the provenance for
        # regenerating B_i when needed.
    }
    np.savez_compressed(path, **arrays)
    metadata = {
        "formal_flag": True,
        "benchmark": benchmark,
        "protocol": protocol_id,
        "allocation_protocol": "GA-NRL-18.0-ALLOCATION-ONLY",
        "population": population,
        "scale": geometry.scale,
        "epsilon": target.epsilon,
        "mean_strength": target.mean_strength,
        "arrays": {name: hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest() for name, value in arrays.items()},
        "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    path.with_suffix(".npz.metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True))


def _run_ieee_allocation_fast(mode: str, root: Path, seed_rows: list[dict], diagnostics: dict) -> None:
    """Run the allocation population at the frozen 0.02 scale.

    The parent V17.1 gate already selected h*=0.02 and rank=1 for IEEE-118.
    Allocation only needs local mode moments, so it uses the immutable first
    64 centres and eight directions/centre (the same geometry direction
    artifact, prefix-sliced). This avoids recomputing the 128-direction
    activity population that belongs to the historical surrogate protocol.
    """
    protocol = replace(REFROZEN_PROTOCOL, geometry_scales=(0.02,), geometry_directions_per_center=8, activity_directions_per_center=8, ieee_activity_directions_per_center=8)
    context = build_context("ieee118", mode="smoke", protocol=protocol)
    if context.dataset is None:
        diagnostics["ieee118"] = {"status": "FAILED_PRECONDITION", **context.status}
        return
    centers = min(64, len(context.dataset.sensitivity))
    directions = context.geometry_directions.unit_directions[:centers, :8]
    probes = context.geometry_directions.rademacher_probes[:centers, :8]
    stats = context.dataset.standardization
    variation = estimate_directional_variation(
        context.system,
        context.dataset.sensitivity.x_std[:centers],
        context.dataset.sensitivity.z_phys[:centers],
        context.dataset.sensitivity.q_phys[:centers],
        stats.q_std,
        stats.z_std,
        stats.retained_q_indices,
        directions,
        probes,
        scales=(0.02,),
        solve_target=lambda parameter, initial_state, center_parameter: context.system.continue_between(center_parameter, initial_state, parameter),
        estimator="full_jacobian_matrix",
        parallel_workers=16,
    )
    estimate = variation.sensitivity_estimates[0.02]
    projected, _, _ = project_sensitivity_spectrum(estimate.normalized_matrix)
    subspace = identify_dominant_subspace(projected, rank_cap=1)
    geometry = build_local_mode_geometry(variation.energies[0.02].reshape(centers, 8), directions, variation.valid_pair_mask.reshape(centers, 8), scale=0.02)
    target = build_mode_capacity_targets(geometry, subspace.basis)
    _write_target_artifact(root, "ieee118", target, geometry, protocol_id=protocol.identifier, population="frozen_64_centers_x_8_directions")
    target_report = validate_capacity_target(target)
    valid = target.valid_centers & np.isfinite(target.weights).all(axis=1)
    x = context.dataset.sensitivity.x_std[:centers][valid]
    y = target.weights[valid]
    for seed in (0, 1, 2):
        fit = fit_allocation_router(x, y, max_epochs=120, patience=20, seed=seed, sensitivity_basis=target.basis, mode_eigenvalues=subspace.eigenvalues[:target.rank])
        metrics = evaluate_allocation_router(fit.router, x, y)
        seed_rows.append({"benchmark": "ieee118", "seed": seed, "status": fit.status, "rank": target.rank, "centers": int(valid.sum()), "directions_per_center": 8, "train_loss": fit.train_loss, "validation_loss": fit.validation_loss, "allocation_mse": metrics["mse"], "conservation_max_error": metrics["max_conservation_error"], "mean_capacity": metrics["mean_target_capacity"], "geometry_conservation_error": target_report["conservation_max_error"]})
    diagnostics["ieee118"] = {"status": "RESOLVED", "population": "frozen_64_centers_x_8_directions", "selected_scale": 0.02, "rank": target.rank, "valid_centers": int(valid.sum()), "invalid_pair_rate": variation.invalid_rate, **target_report, "seeds": [row for row in seed_rows if row["benchmark"] == "ieee118"]}


def run(mode: str = "smoke", output_root: str | Path = "results/ga_nrl", protocol: str | None = None, benchmarks: tuple[str, ...] = ("synthetic", "ieee118")) -> dict:
    if protocol == "17.1":
        os.environ["IMPLICIT_SURROGATE_PROTOCOL_ID"] = "GA-NRL-17.1-RE-FROZEN"
    root = Path(output_root)
    rows: list[dict] = []
    diagnostics: dict = {}
    seed_rows: list[dict] = []
    if "ieee118" in benchmarks and mode == "formal":
        _run_ieee_allocation_fast(mode, root, seed_rows, diagnostics)
    for benchmark in tuple(item for item in benchmarks if not (item == "ieee118" and mode == "formal")):
        context = run_system_sensitivity(build_context(benchmark, mode=mode))
        target = context.ga_nrl_allocation
        if target is None or context.subspace is None or context.dataset is None:
            diagnostics[benchmark] = {"status": context.status.get("ga_nrl_allocation", "NOT_APPLICABLE"), "reason": context.status.get("ga_nrl_allocation_reason", "")}
            continue
        valid = target.valid_centers & np.isfinite(target.weights).all(axis=1)
        x = context.dataset.sensitivity.x_std[: target.num_centers][valid]
        y = target.weights[valid]
        eigenvalues = context.subspace.eigenvalues[: target.rank]
        if context.final_variation is not None and context.selected_scale is not None:
            dpc = context.final_variation.valid_pair_mask.size // target.num_centers
            geometry = build_local_mode_geometry(
                context.final_variation.energies[context.selected_scale].reshape(target.num_centers, dpc),
                context.geometry_directions.unit_directions[:target.num_centers, :dpc],
                context.final_variation.valid_pair_mask.reshape(target.num_centers, dpc),
                scale=float(context.selected_scale),
            )
            _write_target_artifact(root, benchmark, target, geometry, protocol_id=context.protocol.identifier, population=f"frozen_{target.num_centers}_centers_x_{dpc}_directions")
        seeds = [2026] if mode == "smoke" else [0, 1, 2]
        benchmark_seed_rows = []
        for seed in seeds:
            fit = fit_allocation_router(x, y, max_epochs=40 if mode == "smoke" else 250, patience=10 if mode == "smoke" else 30, seed=seed, sensitivity_basis=target.basis, mode_eigenvalues=eigenvalues)
            metrics = evaluate_allocation_router(fit.router, x, y)
            benchmark_seed_rows.append({"seed": seed, "status": fit.status, "train_loss": fit.train_loss, "validation_loss": fit.validation_loss, **metrics})
            rows.append({"benchmark": benchmark, "seed": seed, "status": fit.status, "rank": target.rank, "centers": int(valid.sum()), "train_loss": fit.train_loss, "validation_loss": fit.validation_loss, "allocation_mse": metrics["mse"], "conservation_max_error": metrics["max_conservation_error"], "mean_capacity": metrics["mean_target_capacity"], "geometry_conservation_error": context.ga_nrl_diagnostics.get("conservation_max_error", np.nan)})
        diagnostics[benchmark] = {"seeds": benchmark_seed_rows, **context.ga_nrl_diagnostics}
    rows.extend(seed_rows)
    _merge_results(root / "allocation_router.csv", rows, diagnostics)
    return diagnostics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--output-root", default="results/ga_nrl")
    parser.add_argument("--protocol", choices=("17.0", "17.1"), default=None)
    parser.add_argument("--benchmark", choices=("synthetic", "ieee118", "all"), default="all")
    args = parser.parse_args()
    benchmarks = ("synthetic", "ieee118") if args.benchmark == "all" else (args.benchmark,)
    print(json.dumps(run(args.mode, args.output_root, args.protocol, benchmarks), indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
