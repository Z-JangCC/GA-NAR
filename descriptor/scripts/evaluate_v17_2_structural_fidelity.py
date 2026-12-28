"""Evaluate model Jacobian, finite-scale geometry, curvature, and boundary fidelity."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from scipy.stats import spearmanr

from implicit_surrogate.core.datatypes import DatasetBundle, DatasetSplit, StandardizationStatistics
from implicit_surrogate.core.protocol import REFROZEN_PROTOCOL
from implicit_surrogate.evaluation.structural_fidelity import (
    directional_curvature,
    model_output,
    model_output_jacobian,
    relative_frobenius_error,
    relative_vector_error,
)
from implicit_surrogate.models.parameter_matching import find_parameter_matched_width
from implicit_surrogate.models.registry import MODEL_SPECS, build_model
from implicit_surrogate.sensitivity.directions import generate_probe_directions
from implicit_surrogate.derivatives.implicit_jvp import implicit_solution_jacobian


MODELS = tuple(spec.registry_name for spec in MODEL_SPECS)
FORMAL_SEEDS = (0, 1, 2)
DISPLAY = {spec.registry_name: spec.display_name for spec in MODEL_SPECS}
CHECKPOINTS = {
    "synthetic": Path("artifacts/v17_1/formal_runs/checkpoints/1789724504970943"),
    "ieee118": Path("artifacts/v17_1/formal_runs/checkpoints/1789812230962696"),
}
if not CHECKPOINTS["ieee118"].exists():
    CHECKPOINTS["ieee118"] = Path("artifacts/v17_1/formal_runs/checkpoints/1789736664305231")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row}) if rows else ["status"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _load_frozen_context(benchmark: str):
    system = __import__("implicit_surrogate.systems.synthetic", fromlist=["SyntheticImplicitSystem"]).SyntheticImplicitSystem() if benchmark == "synthetic" else __import__("implicit_surrogate.systems.power_flow", fromlist=["ACPowerFlowSystem", "ReducedStateACPowerFlowSystem"]).ReducedStateACPowerFlowSystem(__import__("implicit_surrogate.systems.power_flow", fromlist=["ACPowerFlowSystem"]).ACPowerFlowSystem())
    root = Path("artifacts/v17_1/datasets") / benchmark
    prefix = "synthetic" if benchmark == "synthetic" else "ieee118"
    def split(name: str) -> DatasetSplit:
        arrays = np.load(root / f"{prefix}_{name}.npz")
        return DatasetSplit(arrays["q_phys"], arrays["z_phys"], arrays["x_std"], arrays["y_std"], arrays["sample_ids"], {"split": name})
    stats_payload = json.loads((root / "standardization_statistics.json").read_text())
    stats = StandardizationStatistics(
        np.asarray(stats_payload["q_mean"], dtype=np.float64),
        np.asarray(stats_payload["q_std"], dtype=np.float64),
        np.asarray(stats_payload["z_mean"], dtype=np.float64),
        np.asarray(stats_payload["z_std"], dtype=np.float64),
        np.asarray(stats_payload["retained_q_indices"], dtype=np.int64),
        np.asarray(stats_payload["removed_q_indices"], dtype=np.int64),
    )
    dataset = DatasetBundle(split("train"), split("prediction"), split("sensitivity"), split("validation"), split("test"), split("representation_probe"), stats, metadata={"benchmark": benchmark, "protocol": "GA-NRL-17.1-RE-FROZEN"})
    return SimpleNamespace(benchmark_name=benchmark, system=system, dataset=dataset)


def _load_model(context, name: str, seed: int, matched_width: int | None):
    path = CHECKPOINTS[context.benchmark_name] / f"{context.benchmark_name}_{name}_seed{seed}.pt"
    if not path.exists() and context.benchmark_name == "ieee118" and name in {"relu_mlp", "swiglu_mlp"}:
        path = Path("artifacts/v17_1/formal_runs/checkpoints/1789728134581355") / f"{context.benchmark_name}_{name}_seed{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state_basis = payload["model_state"].get("sensitivity_basis")
    rank = int(state_basis.shape[1]) if state_basis is not None else 1
    basis = np.zeros((context.dataset.train.x_std.shape[1], rank), dtype=np.float32)
    model = build_model(
        name,
        context.dataset.train.x_std.shape[1],
        context.dataset.train.y_std.shape[1],
        basis,
        seed=seed,
        matched_width=matched_width,
    )
    model.load_state_dict(payload["model_state"])
    return model


def _true_jacobian(context, x: np.ndarray, q: np.ndarray, z: np.ndarray) -> np.ndarray:
    stats = context.dataset.standardization
    return implicit_solution_jacobian(
        context.system,
        z,
        q,
        stats.q_std,
        stats.z_std,
        stats.retained_q_indices,
    )


def _solve_endpoint(context, q: np.ndarray, z: np.ndarray, x: np.ndarray, direction: np.ndarray, scale: float):
    stats = context.dataset.standardization
    x_target = x + scale * direction
    q_target = stats.q_mean.copy()
    q_target[stats.retained_q_indices] = stats.q_mean[stats.retained_q_indices] + stats.q_std[stats.retained_q_indices] * x_target
    if context.benchmark_name == "ieee118":
        z_target = context.system.continue_between(q, z, q_target)
    else:
        z_target = context.system.solve_state(q_target, initial_state=z)
    return x_target, q_target, z_target


def _model_basis(context, model):
    return np.asarray(model.sensitivity_basis.detach().cpu().numpy()) if hasattr(model, "sensitivity_basis") else None


def evaluate_context(context, output_root: Path, centers: int = 64, directions_per_center: int = 8) -> tuple[list[dict], list[dict], list[dict]]:
    if context.dataset is None:
        return [], [], [{"benchmark": context.benchmark_name, "status": "NOT_APPLICABLE", "reason": "missing resolved V17.1 context"}]
    centers = min(centers, len(context.dataset.test))
    x_centers = context.dataset.test.x_std[:centers]
    q_centers = context.dataset.test.q_phys[:centers]
    z_centers = context.dataset.test.z_phys[:centers]
    seed = 17200 if context.benchmark_name == "synthetic" else 17201
    directions = generate_probe_directions(centers, x_centers.shape[1], directions_per_center=directions_per_center, seed=seed)
    scales = tuple(float(value) for value in REFROZEN_PROTOCOL.geometry_scales)
    full_payload = torch.load(CHECKPOINTS[context.benchmark_name] / f"{context.benchmark_name}_full_sensitivity_informed_model_seed0.pt", map_location="cpu", weights_only=False)
    full_rank = int(full_payload["model_state"]["sensitivity_basis"].shape[1])
    matched_template = build_model("full_sensitivity_informed_model", x_centers.shape[1], context.dataset.test.y_std.shape[1], np.zeros((x_centers.shape[1], full_rank), dtype=np.float32), seed=999)
    matched_width = find_parameter_matched_width(x_centers.shape[1], context.dataset.test.y_std.shape[1], sum(p.numel() for p in matched_template.parameters()))
    jacobian_rows: list[dict] = []
    geometry_rows: list[dict] = []
    curvature_rows: list[dict] = []
    for model_name in MODELS:
        for seed_model in FORMAL_SEEDS:
            model = _load_model(context, model_name, seed_model, matched_width)
            model_j_errors = []
            geometry_errors = []
            curvature_errors = []
            system_activity = []
            model_activity = []
            for center_index in range(centers):
                x = x_centers[center_index]
                q = q_centers[center_index]
                z = z_centers[center_index]
                true_j = _true_jacobian(context, x, q, z)
                pred_j = model_output_jacobian(model, x)
                model_j_errors.append(relative_frobenius_error(pred_j, true_j))
                for direction_index in range(directions_per_center):
                    direction = directions[center_index, direction_index]
                    plus = _solve_endpoint(context, q, z, x, direction, scales[0])
                    minus = _solve_endpoint(context, q, z, x, direction, -scales[0])
                    true_plus_j = _true_jacobian(context, plus[0], plus[1], plus[2])
                    true_minus_j = _true_jacobian(context, minus[0], minus[1], minus[2])
                    true_delta = (true_plus_j - true_minus_j) / (2.0 * scales[0])
                    pred_plus_j = model_output_jacobian(model, plus[0])
                    pred_minus_j = model_output_jacobian(model, minus[0])
                    pred_delta = (pred_plus_j - pred_minus_j) / (2.0 * scales[0])
                    geometry_errors.append(relative_frobenius_error(pred_delta, true_delta))
                    center_value = model_output(model, x)
                    pred_plus = model_output(model, plus[0])
                    pred_minus = model_output(model, minus[0])
                    true_center = (z - context.dataset.standardization.z_mean) / context.dataset.standardization.z_std
                    true_plus = (plus[2] - context.dataset.standardization.z_mean) / context.dataset.standardization.z_std
                    true_minus = (minus[2] - context.dataset.standardization.z_mean) / context.dataset.standardization.z_std
                    curvature_rows.append({
                        "benchmark": context.benchmark_name,
                        "model": model_name,
                        "seed": seed_model,
                        "center": center_index,
                        "direction": direction_index,
                        "curvature_relative_error": relative_vector_error(directional_curvature(pred_plus, center_value, pred_minus, scales[0]), directional_curvature(true_plus, true_center, true_minus, scales[0])),
                    })
                    system_activity.append(float(np.sum(true_delta * true_delta)))
                    model_activity.append(float(np.sum(pred_delta * pred_delta)))
            rho = spearmanr(system_activity, model_activity).statistic if len(system_activity) > 1 else np.nan
            # The V17.1 dominant basis is not serialized as a standalone
            # artifact; subspace overlap is therefore left N/A until that
            # reference basis is explicitly persisted.
            overlap = np.nan
            jacobian_rows.append({
                "benchmark": context.benchmark_name,
                "model": model_name,
                "display_name": DISPLAY[model_name],
                "seed": seed_model,
                "jacobian_relative_error_mean": float(np.mean(model_j_errors)),
                "jacobian_relative_error_median": float(np.median(model_j_errors)),
                "finite_scale_relative_error_mean": float(np.mean(geometry_errors)),
                "finite_scale_relative_error_median": float(np.median(geometry_errors)),
                "activity_spearman": float(rho),
                "dominant_subspace_overlap": overlap,
                "status": "RESOLVED",
            })
            geometry_rows.append({
                "benchmark": context.benchmark_name,
                "model": model_name,
                "seed": seed_model,
                "scale": scales[0],
                "finite_scale_relative_error_mean": float(np.mean(geometry_errors)),
                "finite_scale_relative_error_p90": float(np.quantile(geometry_errors, 0.90)),
                "status": "RESOLVED",
            })
    _write_csv(output_root / "structural_jacobian.csv", jacobian_rows)
    _write_csv(output_root / "finite_scale_geometry.csv", geometry_rows)
    _write_csv(output_root / "curvature.csv", curvature_rows)
    return jacobian_rows, geometry_rows, curvature_rows


def main() -> int:
    os.environ["IMPLICIT_SURROGATE_PROTOCOL_ID"] = "GA-NRL-17.1-RE-FROZEN"
    output_root = Path(os.environ.get("IMPLICIT_SURROGATE_V17_2_RESULTS_ROOT", "results/v17_2"))
    output_root.mkdir(parents=True, exist_ok=True)
    centers = int(os.environ.get("GA_NRL_V17_2_CENTERS", "64"))
    directions = int(os.environ.get("GA_NRL_V17_2_DIRECTIONS", "8"))
    all_jacobian, all_geometry, all_curvature = [], [], []
    for benchmark in ("synthetic", "ieee118"):
        context = _load_frozen_context(benchmark)
        rows_j, rows_g, rows_c = evaluate_context(context, output_root, centers=centers, directions_per_center=directions)
        all_jacobian.extend(rows_j); all_geometry.extend(rows_g); all_curvature.extend(rows_c)
    _write_csv(output_root / "structural_jacobian.csv", all_jacobian)
    _write_csv(output_root / "finite_scale_geometry.csv", all_geometry)
    _write_csv(output_root / "curvature.csv", all_curvature)
    summary = {"protocol": "GA-NRL-17.2-STRUCTURAL-FIDELITY", "benchmarks": ["synthetic", "ieee118"], "centers": centers, "directions_per_center": directions, "status": "RESOLVED" if all_jacobian else "UNRESOLVED"}
    (output_root / "structural_fidelity_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
