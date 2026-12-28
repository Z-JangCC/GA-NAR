"""Compute Appendix J signal-ratio diagnostics on the full IEEE v2 bank."""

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


SCALES = (0.02, 0.01, 0.005, 0.0025)
THRESHOLD = 1e-8


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def compute(dataset: Path, geometry: Path, output: Path) -> dict:
    dataset, geometry, output = dataset.resolve(), geometry.resolve(), output.resolve()
    gate_path = geometry / "gate_summary.json"
    meta_path = geometry / "geometry.json"
    array_path = geometry / "geometry.npz"
    gate = json.loads(gate_path.read_text())
    meta = json.loads(meta_path.read_text())
    if (gate["status"] != "FAIL_NECESSARY_CRITERIA" or
            gate["geometry_npz_sha256"] != sha(array_path) or
            gate["geometry_json_sha256"] != sha(meta_path) or
            gate["dataset_sha256"] != sha(dataset)):
        raise ValueError("IEEE v2 geometry gate/assets are not hash-bound")
    with np.load(dataset, allow_pickle=False) as data:
        q_scale = data["q_scale"]
        z_scale = data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        train = data["train"].astype(int)
        q = data["q"]
    with np.load(array_path, allow_pickle=False) as arrays:
        centers = arrays["centers"]
        states = arrays["states"]
        center_indices = arrays["center_indices"].astype(int)
        hutchinson = arrays["hutchinson"]
        scores = arrays["scores"]
        valid = arrays["valid"]
    count = len(centers)
    if (count != 1024 or states.shape != (count, 181) or
            hutchinson.shape != (count, 8, q_scale.size) or
            scores.shape != (count, len(SCALES), 8) or
            valid.shape != scores.shape or not valid.all() or
            len(retained) != 180 or not np.array_equal(centers, q[center_indices]) or
            not np.isin(center_indices, train).all() or
            len(np.unique(center_indices)) != count):
        raise ValueError("IEEE v2 JVP input has incomplete or non-train geometry")
    system = make_system("ieee118_acpf")
    energy = np.empty(count, dtype=np.float64)
    residual_rms = np.empty(count, dtype=np.float64)
    started = time.perf_counter()
    for index in range(count):
        probes = q_scale * hutchinson[index]
        full_jvp = solution_sensitivity_jvps(system, states[index], centers[index], probes)
        reduced_jvp = full_jvp[:, retained] / z_scale
        if not np.isfinite(reduced_jvp).all():
            raise FloatingPointError(f"non-finite reduced JVP at center {index}")
        energy[index] = float(np.mean(np.sum(reduced_jvp**2, axis=1)))
        residual = system.residual(states[index], centers[index])
        residual_rms[index] = float(np.sqrt(np.mean(residual**2)))
        if (index + 1) % 256 == 0:
            print(f"IEEE v2 JVP centers: {index + 1}/{count}", flush=True)
    elapsed = time.perf_counter() - started
    if not np.isfinite(energy).all() or np.any(energy <= 0):
        raise ValueError("invalid full-bank standardized JVP energy")
    output.mkdir(parents=True, exist_ok=True)
    vectors_path = output / "jvp_energy.npz"
    np.savez_compressed(vectors_path, center_index=np.arange(count),
                        jvp_energy=energy, residual_rms=residual_rms)
    rows = []
    half = count // 2
    for family in ("rho", "pi"):
        scale_index = SCALES.index(float(meta[f"h_{family}"]))
        if scale_index + 1 >= len(SCALES):
            raise ValueError("selected scale has no adjacent candidate")
        for split, part in (("A", slice(0, half)), ("B", slice(half, count))):
            paired = valid[part, scale_index].all(axis=1) & valid[part, scale_index + 1].all(axis=1)
            denominator = float(np.mean(energy[part][paired]))
            if not np.isfinite(denominator) or denominator <= 0:
                raise ValueError("invalid A/B JVP signal denominator")
            for selected_scale in (scale_index, scale_index + 1):
                numerator = float(np.mean(scores[part, selected_scale, 0][paired]))
                ratio = numerator / (denominator + np.finfo(float).eps)
                rows.append({"system": "ieee118_acpf_v2", "target_family": family,
                             "split": split, "scale": SCALES[selected_scale],
                             "paired_center_count": int(paired.sum()),
                             "response_moment_trace": numerator,
                             "standardized_jvp_rms_squared": denominator,
                             "eta_nonlinear_response": ratio,
                             "threshold": THRESHOLD, "pass": bool(ratio >= THRESHOLD),
                             "source": str(array_path), "source_sha256": sha(array_path),
                             "status": "NEW_V2_BANK_DIAGNOSTIC_NOT_FULL_APPENDIX_J_CERTIFICATE"})
    csv_path = output / "signal_ratios.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    supplement_path = output / "gate_supplement_jvp.csv"
    supplement = []
    for family, metric in (("rho", "eta_rho_min"), ("pi", "eta_alloc_min")):
        minimum_row = min((row for row in rows if row["target_family"] == family),
                          key=lambda row: row["eta_nonlinear_response"])
        supplement.append({"system": "ieee118_acpf_v2", "metric": metric,
                           "value": minimum_row["eta_nonlinear_response"],
                           "threshold": f">={THRESHOLD:g}",
                           "pass": minimum_row["pass"],
                           "source": str(csv_path), "source_sha256": sha(csv_path),
                           "scale": minimum_row["scale"],
                           "sample_count": minimum_row["paired_center_count"],
                           "status": "NEW_V2_BANK_DIAGNOSTIC_NOT_FULL_APPENDIX_J_CERTIFICATE"})
    with supplement_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(supplement[0]))
        writer.writeheader()
        writer.writerows(supplement)
    workspace = Path(__file__).resolve().parents[3]
    report = {
        "status": "NEW_V2_BANK_SIGNAL_RATIOS_COMPLETE_GATE_STILL_FAIL",
        "protocol_id": gate["protocol_id"],
        "centers_processed": count,
        "hutchinson_directions_per_center": hutchinson.shape[1],
        "jvp_factorizations": count,
        "linear_rhs_actions": count * hutchinson.shape[1],
        "physical_solver_calls": 0,
        "elapsed_seconds": elapsed,
        "target_minima": {family: min(row["eta_nonlinear_response"] for row in rows
                                      if row["target_family"] == family)
                          for family in ("rho", "pi")},
        "all_signal_ratios_pass": all(row["pass"] for row in rows),
        "max_center_residual_rms": float(np.max(residual_rms)),
        "dataset_sha256": sha(dataset),
        "geometry_npz_sha256": sha(array_path),
        "geometry_json_sha256": sha(meta_path),
        "gate_summary_sha256": sha(gate_path),
        "vectors_sha256": sha(vectors_path),
        "signal_ratios_sha256": sha(csv_path),
        "gate_supplement_sha256": sha(supplement_path),
        "audit_code_sha256": sha(Path(__file__)),
        "jvp_code_sha256": sha(workspace / "ganar/sensitivity/implicit_jvp.py"),
        "system_code_sha256": sha(workspace / "ganar/systems/ac_power_flow.py"),
        "appendix_j_certificate": False,
        "reason": "Necessary E_proj/Q_sub/S_rho/S_pi criteria remain failed; this completes only the two JVP-normalized signal ratios.",
    }
    (output / "status.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compute(args.dataset, args.geometry, args.out)
    print(json.dumps({key: report[key] for key in (
        "status", "centers_processed", "jvp_factorizations", "linear_rhs_actions",
        "elapsed_seconds", "target_minima", "all_signal_ratios_pass",
        "appendix_j_certificate")}, indent=2))


if __name__ == "__main__":
    main()
