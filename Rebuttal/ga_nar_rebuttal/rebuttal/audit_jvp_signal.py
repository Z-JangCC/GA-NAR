"""Retrospective Appendix J signal-ratio denominators on archived centers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from ganar.sensitivity.implicit_jvp import solution_sensitivity_jvps
from ganar.systems import make_system


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
SCALES = (0.02, 0.01, 0.005, 0.0025)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def analyze(system_name: str, root: Path, output: Path, max_centers: int | None) -> dict:
    system = make_system(system_name)
    workspace = Path(__file__).resolve().parents[3]
    data_path = root / "data_store/processed" / system_name / "dataset.npz"
    geometry_path = root / "data_store/geometry" / system_name / "geometry.npz"
    meta_path = geometry_path.with_suffix(".json")
    with np.load(data_path) as data, np.load(geometry_path) as geometry:
        q_scale = data["q_scale"]
        z_scale = data["z_scale"]
        centers = geometry["centers"]
        states = geometry["states"]
        hutchinson = geometry["hutchinson"]
        scores = geometry["scores"]
        valid = geometry["valid"]
    meta = json.loads(meta_path.read_text())
    count = len(centers) if max_centers is None else min(max_centers, len(centers))
    if count < 1:
        raise ValueError("max-centers must be positive")
    if (len(states) != len(centers) or len(hutchinson) != len(centers) or
            scores.shape[:2] != (len(centers), len(SCALES))):
        raise ValueError(f"archived geometry arrays are not aligned: {system_name}")
    energies = np.full(len(centers), np.nan, dtype=np.float64)
    residual_rms = np.full(len(centers), np.nan, dtype=np.float64)
    start = time.perf_counter()
    for index in range(count):
        physical_directions = q_scale * hutchinson[index]
        jvp = solution_sensitivity_jvps(system, states[index], centers[index],
                                         physical_directions) / z_scale
        if not np.isfinite(jvp).all():
            raise FloatingPointError(f"non-finite JVP at {system_name} center {index}")
        energies[index] = float(np.mean(np.sum(jvp ** 2, axis=-1)))
        residual = system.residual(states[index], centers[index])
        residual_rms[index] = float(np.sqrt(np.mean(residual ** 2)))
        if (index + 1) % 128 == 0 or index + 1 == count:
            print(f"{system_name}: {index + 1}/{count} centers", flush=True)
    wall = time.perf_counter() - start
    output.mkdir(parents=True, exist_ok=True)
    vector_path = output / "jvp_energy.npz"
    np.savez_compressed(vector_path, jvp_energy=energies[:count],
                        residual_rms=residual_rms[:count],
                        center_index=np.arange(count))
    rows = []
    if max_centers is None:
        half = len(centers) // 2
        for family in ("rho", "pi"):
            scale_index = SCALES.index(float(meta[f"h_{family}"]))
            if scale_index + 1 >= len(SCALES):
                raise ValueError(f"selected scale has no adjacent pair: {system_name} {family}")
            for split, part in (("A", slice(0, half)), ("B", slice(half, len(centers)))):
                paired_valid = (valid[part, scale_index].all(axis=1) &
                                valid[part, scale_index + 1].all(axis=1))
                denominator = float(np.mean(energies[part][paired_valid]))
                if not np.isfinite(denominator) or denominator <= 0:
                    raise ValueError(f"invalid JVP denominator: {system_name} {split}")
                for scale_id in (scale_index, scale_index + 1):
                    numerator = float(np.mean(scores[part, scale_id, 0][paired_valid]))
                    ratio = numerator / (denominator + np.finfo(np.float64).eps)
                    rows.append({"system": system_name, "target_family": family,
                                 "split": split, "scale": SCALES[scale_id],
                                 "paired_center_count": int(paired_valid.sum()),
                                 "response_moment_trace": numerator,
                                 "standardized_jvp_rms_squared": denominator,
                                 "eta_nonlinear_response": ratio,
                                 "threshold": 1e-8, "pass": ratio >= 1e-8,
                                 "status": "RETROSPECTIVE_ARCHIVED_BANK_NOT_ORIGINAL_CERTIFICATE"})
        csv_path = output / "signal_ratios.csv"
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    report = {
        "system": system_name, "status": "RETROSPECTIVE_COMPLETE" if max_centers is None else "SMOKE_ONLY",
        "centers_total": len(centers), "centers_processed": count,
        "hutchinson_directions_per_center": hutchinson.shape[1],
        "jvp_factorizations": count,
        "linear_rhs_actions": count * hutchinson.shape[1],
        "physical_solver_calls": 0,
        "elapsed_seconds": wall,
        "max_center_residual_rms": float(np.max(residual_rms[:count])),
        "min_jvp_energy": float(np.min(energies[:count])),
        "max_jvp_energy": float(np.max(energies[:count])),
        "target_minima": {family: min(row["eta_nonlinear_response"] for row in rows
                                      if row["target_family"] == family)
                          for family in ("rho", "pi")} if rows else {},
        "source_dataset_sha256": sha(data_path),
        "source_geometry_sha256": sha(geometry_path),
        "source_geometry_meta_sha256": sha(meta_path),
        "source_jvp_code_sha256": sha(workspace / "ganar/sensitivity/implicit_jvp.py"),
        "source_system_code_sha256": sha(workspace / "ganar/systems" / {
            "ieee118_acpf": "ac_power_flow.py", "kuramoto64": "kuramoto.py",
            "nonlinear_heat_fem": "nonlinear_heat.py"}[system_name]),
        "vectors_sha256": sha(vector_path),
        "protocol": "ARCHIVED_GEOMETRY_BANK_RETROSPECTIVE_NO_GATE_PROMOTION",
    }
    (output / "status.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--systems", default="all")
    parser.add_argument("--max-centers", type=int)
    args = parser.parse_args()
    selected = SYSTEMS if args.systems == "all" else tuple(args.systems.split(","))
    if not selected or any(system not in SYSTEMS for system in selected):
        raise ValueError(f"unknown systems: {selected}")
    reports = [analyze(system, args.source_root.resolve(), args.out.resolve() / system,
                       args.max_centers) for system in selected]
    print(json.dumps([{key: report[key] for key in (
        "system", "status", "centers_processed", "linear_rhs_actions", "elapsed_seconds", "target_minima",
    )} for report in reports], indent=2))


if __name__ == "__main__":
    main()
