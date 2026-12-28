"""Diagnostic scaled Jacobian/JVP checks for the IEEE v2 output protocol."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse

from ganar.sensitivity.implicit_jvp import solution_sensitivity_jvp
from ganar.solvers.continuation import continue_from_center
from ganar.systems import make_system


RESIDUAL_STEPS = (1e-4, 1e-5, 1e-6)
SOLUTION_STEPS = (1e-3, 1e-4, 1e-5)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def relative(first: np.ndarray, second: np.ndarray) -> float:
    return float(np.linalg.norm(first - second) /
                 (np.linalg.norm(first) + np.linalg.norm(second) + 1e-12))


def as_dense(value) -> np.ndarray:
    return value.toarray() if sparse.issparse(value) else np.asarray(value, dtype=float)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    geometry = args.geometry.resolve()
    with np.load(dataset, allow_pickle=False) as data:
        q_scale = data["q_scale"]
        z_scale = data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
    with np.load(geometry / "geometry.npz", allow_pickle=False) as bank:
        centers = bank["centers"]
        states = bank["states"]
        center_indices = bank["center_indices"]
    if centers.shape[0] != 1024 or states.shape[1] != 181 or len(retained) != 180:
        raise ValueError("IEEE v2 derivative audit requires the complete 1024-center bank")
    system = make_system("ieee118_acpf")
    rows = []
    for state_number, center_index in enumerate((0, len(centers) // 2, len(centers) - 1)):
        q, z = centers[center_index], states[center_index]
        rng = np.random.default_rng(20261107 + state_number)
        vx = rng.normal(size=q.shape[0]); vx /= np.linalg.norm(vx)
        vy = rng.normal(size=len(retained)); vy /= np.linalg.norm(vy)
        state_v = np.zeros_like(z)
        state_v[retained] = z_scale * vy
        parameter_v = q_scale * vx
        j_state = as_dense(system.jacobian_state(z, q))
        j_parameter = as_dense(system.jacobian_parameter(z, q))
        row_scale = np.maximum(np.linalg.norm(j_state[:, retained] * z_scale[None, :], axis=1), 1e-12)
        analytic_y = (j_state @ state_v) / row_scale
        analytic_x = (j_parameter @ parameter_v) / row_scale
        residual_y = [relative(analytic_y, (system.residual(z + step * state_v, q) -
                                            system.residual(z - step * state_v, q)) /
                                           (2 * step * row_scale))
                      for step in RESIDUAL_STEPS]
        residual_x = [relative(analytic_x, (system.residual(z, q + step * parameter_v) -
                                            system.residual(z, q - step * parameter_v)) /
                                           (2 * step * row_scale))
                      for step in RESIDUAL_STEPS]
        jvp_full = solution_sensitivity_jvp(system, z, q, parameter_v)
        jvp_reduced = jvp_full[retained] / z_scale
        algebraic = relative((j_state[:, retained] @ (z_scale * jvp_reduced)) / row_scale,
                             -analytic_x)
        solution_differences = []
        endpoint_status = []
        for step in SOLUTION_STEPS:
            plus_track, plus_ok, plus_result = continue_from_center(
                system, z, q, q + step * parameter_v)
            minus_track, minus_ok, minus_result = continue_from_center(
                system, z, q, q - step * parameter_v)
            endpoint_status.append(f"{step}:{plus_result.status}:{minus_result.status}")
            if plus_ok and minus_ok:
                solution_differences.append(
                    (plus_track[-1][0][retained] - minus_track[-1][0][retained]) /
                    (2 * step * z_scale))
            else:
                solution_differences.append(None)
        solution_errors = [relative(jvp_reduced, value) if value is not None else None
                           for value in solution_differences]
        stability = [relative(first, second) if first is not None and second is not None else None
                     for first, second in zip(solution_differences, solution_differences[1:])]
        valid_solution = [value for value in solution_errors if value is not None]
        valid_stability = [value for value in stability if value is not None]
        rows.append({
            "system": "ieee118_acpf_v2", "center_index": center_index,
            "source_train_index": int(center_indices[center_index]),
            "state_number": state_number, "q_sha256": array_sha(q),
            "z_full_sha256": array_sha(z), "vx_sha256": array_sha(vx),
            "vy_reduced_sha256": array_sha(vy), "row_scale_sha256": array_sha(row_scale),
            "raw_residual_rms": float(np.sqrt(np.mean(system.residual(z, q) ** 2))),
            "scaled_residual_rms": float(np.sqrt(np.mean((system.residual(z, q) / row_scale) ** 2))),
            "residual_y_rel_min": min(residual_y), "residual_x_rel_min": min(residual_x),
            "residual_y_pass": min(residual_y) <= 1e-6,
            "residual_x_pass": min(residual_x) <= 1e-6,
            "ift_algebraic_rel": algebraic,
            "solution_jvp_rel_min": min(valid_solution) if valid_solution else "",
            "solution_jvp_pass": bool(valid_solution and min(valid_solution) <= 1e-5),
            "adjacent_stability_rel_min": min(valid_stability) if valid_stability else "",
            "adjacent_stability_pass": bool(valid_stability and min(valid_stability) <= 1e-4),
            "endpoint_status": ";".join(endpoint_status),
            "protocol": "IEEE_V2_DIAGNOSTIC_NOT_PRESPECIFIED_APPENDIX_J_CERTIFICATE",
        })
        print(f"center {center_index}: residual {min(residual_y):.3g}/{min(residual_x):.3g}, "
              f"JVP {rows[-1]['solution_jvp_rel_min']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {
        "status": "IEEE_V2_DIAGNOSTIC_COMPLETE",
        "protocol": "IEEE_V2_DIAGNOSTIC_NOT_PRESPECIFIED_APPENDIX_J_CERTIFICATE",
        "rows": len(rows), "dataset_sha256": sha(dataset),
        "geometry_sha256": sha(geometry / "geometry.npz"),
        "all_numeric_checks_pass": all(row["residual_y_pass"] and row["residual_x_pass"] and
                                       row["solution_jvp_pass"] and row["adjacent_stability_pass"]
                                       for row in rows),
        "max_residual_derivative_rel": max(max(row["residual_y_rel_min"], row["residual_x_rel_min"])
                                           for row in rows),
        "max_solution_jvp_rel": max(float(row["solution_jvp_rel_min"]) for row in rows),
        "max_adjacent_stability_rel": max(float(row["adjacent_stability_rel_min"]) for row in rows),
        "appendix_j_certificate": False,
        "reason": "center selection and reference conventions are diagnostic, not prespecified",
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
