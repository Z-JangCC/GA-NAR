"""Retrospective Appendix A/J scaled derivative checks on archived centers."""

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


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
RESIDUAL_STEPS = (1e-4, 1e-5, 1e-6)
SOLUTION_STEPS = (1e-3, 1e-4, 1e-5)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def relative(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) /
                 (np.linalg.norm(a) + np.linalg.norm(b) + 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    workspace = Path(__file__).resolve().parents[3]
    rows = []
    assets = {}
    for system_name in SYSTEMS:
        data_path = root / "data_store/processed" / system_name / "dataset.npz"
        geometry_path = root / "data_store/geometry" / system_name / "geometry.npz"
        with np.load(data_path) as data, np.load(geometry_path) as geometry:
            q_mean, q_scale = data["q_mean"], data["q_scale"]
            z_mean, z_scale = data["z_mean"], data["z_scale"]
            centers, states = geometry["centers"], geometry["states"]
        system = make_system(system_name)
        reference_jacobian = system.jacobian_state(states[0], centers[0])
        if sparse.issparse(reference_jacobian):
            reference_jacobian = reference_jacobian.toarray()
        row_scale = np.maximum(np.linalg.norm(reference_jacobian * z_scale[None, :],
                                              axis=1), 1e-12)
        assets[system_name] = {"dataset_sha256": sha(data_path),
                               "geometry_sha256": sha(geometry_path),
                               "reference_center_index": 0,
                               "reference_q_sha256": array_sha(centers[0]),
                               "reference_z_sha256": array_sha(states[0]),
                               "residual_row_scale_sha256": array_sha(row_scale)}
        for state_number, center_index in enumerate((0, len(centers) // 2, len(centers) - 1)):
            q, z = centers[center_index], states[center_index]
            x, y = (q - q_mean) / q_scale, (z - z_mean) / z_scale
            rng = np.random.default_rng(20261107 + 100 * SYSTEMS.index(system_name) + state_number)
            vx = rng.normal(size=len(x)); vx /= np.linalg.norm(vx)
            vy = rng.normal(size=len(y)); vy /= np.linalg.norm(vy)
            jz = system.jacobian_state(z, q)
            jq = system.jacobian_parameter(z, q)
            analytic_y = (jz @ (z_scale * vy)) / row_scale
            analytic_x = (jq @ (q_scale * vx)) / row_scale
            residual_y = [relative(analytic_y,
                                   (system.residual(z + step * z_scale * vy, q) -
                                    system.residual(z - step * z_scale * vy, q)) /
                                   (2 * step * row_scale)) for step in RESIDUAL_STEPS]
            residual_x = [relative(analytic_x,
                                   (system.residual(z, q + step * q_scale * vx) -
                                    system.residual(z, q - step * q_scale * vx)) /
                                   (2 * step * row_scale)) for step in RESIDUAL_STEPS]
            jvp_std = solution_sensitivity_jvp(system, z, q, q_scale * vx) / z_scale
            algebraic = relative((jz @ (z_scale * jvp_std)) / row_scale, -analytic_x)
            differences = []
            endpoint_status = []
            for step in SOLUTION_STEPS:
                plus_q = q + step * q_scale * vx
                minus_q = q - step * q_scale * vx
                plus_track, plus_ok, plus_result = continue_from_center(system, z, q, plus_q)
                minus_track, minus_ok, minus_result = continue_from_center(system, z, q, minus_q)
                endpoint_status.append(f"{step}:{plus_result.status}:{minus_result.status}")
                differences.append(((plus_track[-1][0] - minus_track[-1][0]) /
                                    (2 * step * z_scale)) if plus_ok and minus_ok else None)
            solution_errors = [relative(jvp_std, value) if value is not None else None
                               for value in differences]
            stability = [relative(a, b) if a is not None and b is not None else None
                         for a, b in zip(differences, differences[1:])]
            valid_solution = [value for value in solution_errors if value is not None]
            valid_stability = [value for value in stability if value is not None]
            rows.append({"system": system_name, "center_index": center_index,
                         "state_number": state_number, "q_sha256": array_sha(q),
                         "z_sha256": array_sha(z), "vx_sha256": array_sha(vx),
                         "vy_sha256": array_sha(vy),
                         "raw_residual_rms": float(np.sqrt(np.mean(system.residual(z, q) ** 2))),
                         "scaled_residual_rms": float(np.sqrt(np.mean((system.residual(z, q) / row_scale) ** 2))),
                         "residual_y_rel_min": min(residual_y),
                         "residual_x_rel_min": min(residual_x),
                         "residual_y_pass": min(residual_y) <= 1e-6,
                         "residual_x_pass": min(residual_x) <= 1e-6,
                         "ift_algebraic_rel": algebraic,
                         "solution_jvp_rel_min": min(valid_solution) if valid_solution else "",
                         "solution_jvp_pass": bool(valid_solution and min(valid_solution) <= 1e-5),
                         "adjacent_stability_rel_min": min(valid_stability) if valid_stability else "",
                         "adjacent_stability_pass": bool(valid_stability and min(valid_stability) <= 1e-4),
                         "endpoint_status": ";".join(endpoint_status),
                         "reference_center_index": 0,
                         "reference_row_scale_sha256": array_sha(row_scale),
                         "protocol": "RETROSPECTIVE_SCALED_NOT_ORIGINAL_PRESPECIFIED_CERTIFICATE"})
            print(f"{system_name}/{center_index}: scaled derivative "
                  f"{min(residual_y):.2g}/{min(residual_x):.2g}, "
                  f"solution JVP {rows[-1]['solution_jvp_rel_min']}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    summary = {"status": "RETROSPECTIVE_NUMERICAL_CHECK",
               "rows": len(rows),
               "all_numeric_thresholds_pass": all(row["residual_y_pass"] and row["residual_x_pass"] and
                                              row["solution_jvp_pass"] and row["adjacent_stability_pass"]
                                              for row in rows),
               "max_scaled_residual_rms": max(row["scaled_residual_rms"] for row in rows),
               "max_residual_derivative_rel_min": max(max(row["residual_y_rel_min"],
                                                      row["residual_x_rel_min"]) for row in rows),
               "max_solution_jvp_rel_min": max(float(row["solution_jvp_rel_min"]) for row in rows),
               "reference_and_probe_selection": "retrospective fixed center indices 0/midpoint/last",
               "full_appendix_j_certificate": False,
               "missing_original_evidence": ["states frozen before NRGD", "nominal reference identity",
                                             "all continuation regularity/domain checks"],
               "asset_hashes": assets,
               "source_jvp_code_sha256": sha(workspace / "ganar/sensitivity/implicit_jvp.py"),
               "source_continuation_code_sha256": sha(workspace / "ganar/solvers/continuation.py")}
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in ("status", "rows", "all_numeric_thresholds_pass",
                                                  "max_residual_derivative_rel_min",
                                                  "max_solution_jvp_rel_min", "full_appendix_j_certificate")},
                     indent=2))


if __name__ == "__main__":
    main()
