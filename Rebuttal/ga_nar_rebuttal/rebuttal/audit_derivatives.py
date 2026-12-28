"""Retrospective derivative/JVP checks on archived real train states."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.solvers.continuation import continue_from_center
from ganar.sensitivity.implicit_jvp import solution_sensitivity_jvp
from ganar.systems import make_system


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
RESIDUAL_STEPS = (1e-4, 1e-5, 1e-6)
SOLUTION_STEPS = (1e-3, 1e-4, 1e-5)


def relative(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) /
                 (np.linalg.norm(a) + np.linalg.norm(b) + 1e-12))


def digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    rows = []
    for system_name in SYSTEMS:
        system = make_system(system_name)
        with np.load(root / "data_store/processed" / system_name / "dataset.npz") as data:
            q_all, z_all, train = data["q"], data["z"], data["train"]
        selected = [int(train[index]) for index in (0, len(train) // 2, len(train) - 1)]
        for state_number, index in enumerate(selected):
            q, z = q_all[index], z_all[index]
            rng = np.random.default_rng(20261107 + 100 * SYSTEMS.index(system_name) + state_number)
            vx = rng.normal(size=len(q)); vx /= np.linalg.norm(vx)
            vy = rng.normal(size=len(z)); vy /= np.linalg.norm(vy)
            j_state = system.jacobian_state(z, q)
            j_parameter = system.jacobian_parameter(z, q)
            analytic_y = j_state @ vy
            analytic_x = j_parameter @ vx
            residual_y = [relative(analytic_y, (system.residual(z + step * vy, q) -
                                                system.residual(z - step * vy, q)) / (2 * step))
                          for step in RESIDUAL_STEPS]
            residual_x = [relative(analytic_x, (system.residual(z, q + step * vx) -
                                                system.residual(z, q - step * vx)) / (2 * step))
                          for step in RESIDUAL_STEPS]
            jvp = solution_sensitivity_jvp(system, z, q, vx)
            algebraic_error = relative(j_state @ jvp, -(j_parameter @ vx))
            solve_differences = []
            endpoint_status = []
            for step in SOLUTION_STEPS:
                plus_track, plus_ok, plus_result = continue_from_center(system, z, q, q + step * vx)
                minus_track, minus_ok, minus_result = continue_from_center(system, z, q, q - step * vx)
                endpoint_status.append(f"{step}:{plus_result.status}:{minus_result.status}")
                if plus_ok and minus_ok:
                    solve_differences.append((plus_track[-1][0] - minus_track[-1][0]) / (2 * step))
                else:
                    solve_differences.append(None)
            solution_errors = [relative(jvp, value) if value is not None else None
                               for value in solve_differences]
            stability = [relative(a, b) if a is not None and b is not None else None
                         for a, b in zip(solve_differences, solve_differences[1:])]
            valid_solution = [value for value in solution_errors if value is not None]
            valid_stability = [value for value in stability if value is not None]
            rows.append({
                "system": system_name, "train_index": index, "state_number": state_number,
                "q_sha256": digest(q), "z_sha256": digest(z),
                "vx_sha256": digest(vx), "vy_sha256": digest(vy),
                "raw_residual_rms": float(np.sqrt(np.mean(system.residual(z, q) ** 2))),
                "residual_y_rel_min": min(residual_y),
                "residual_x_rel_min": min(residual_x),
                "residual_y_pass_le_1e_minus_6": min(residual_y) <= 1e-6,
                "residual_x_pass_le_1e_minus_6": min(residual_x) <= 1e-6,
                "ift_algebraic_rel": algebraic_error,
                "jvp_solution_rel_min": min(valid_solution) if valid_solution else "",
                "jvp_solution_pass_le_1e_minus_5": bool(valid_solution and min(valid_solution) <= 1e-5),
                "adjacent_stability_rel_min": min(valid_stability) if valid_stability else "",
                "adjacent_stability_pass_le_1e_minus_4": bool(valid_stability and min(valid_stability) <= 1e-4),
                "continuation_status": ";".join(endpoint_status),
                "protocol": "RETROSPECTIVE_RAW_COORDINATES_NOT_APPENDIX_J_CERTIFICATE",
            })
            print(f"{system_name}/{state_number}: residual_y={min(residual_y):.3g} "
                  f"residual_x={min(residual_x):.3g} jvp={rows[-1]['jvp_solution_rel_min']}",
                  flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"states": len(rows), "residual_failures": sum(
        not r["residual_y_pass_le_1e_minus_6"] or not r["residual_x_pass_le_1e_minus_6"] for r in rows),
        "jvp_failures": sum(not r["jvp_solution_pass_le_1e_minus_5"] for r in rows)}, indent=2))


if __name__ == "__main__":
    main()
