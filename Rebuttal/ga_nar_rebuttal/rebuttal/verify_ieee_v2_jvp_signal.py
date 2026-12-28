"""Verify IEEE v2 JVP signal ratios from saved vectors and physical spot checks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ganar.sensitivity.implicit_jvp import solution_sensitivity_jvps
from ganar.systems import make_system
from rebuttal.audit_ieee_v2_jvp_signal import SCALES, sha


SPOT_CENTERS = (0, 512, 1023)


def verify(dataset: Path, geometry: Path, audit: Path) -> dict:
    dataset, geometry, audit = dataset.resolve(), geometry.resolve(), audit.resolve()
    report = json.loads((audit / "status.json").read_text())
    vector_path = audit / "jvp_energy.npz"
    ratio_path = audit / "signal_ratios.csv"
    supplement_path = audit / "gate_supplement_jvp.csv"
    geometry_path = geometry / "geometry.npz"
    meta_path = geometry / "geometry.json"
    gate_path = geometry / "gate_summary.json"
    workspace = Path(__file__).resolve().parents[3]
    source_paths = {
        "dataset_sha256": dataset,
        "geometry_npz_sha256": geometry_path,
        "geometry_json_sha256": meta_path,
        "gate_summary_sha256": gate_path,
        "vectors_sha256": vector_path,
        "signal_ratios_sha256": ratio_path,
        "gate_supplement_sha256": supplement_path,
        "audit_code_sha256": Path(__file__).with_name("audit_ieee_v2_jvp_signal.py"),
        "jvp_code_sha256": workspace / "ganar/sensitivity/implicit_jvp.py",
        "system_code_sha256": workspace / "ganar/systems/ac_power_flow.py",
    }
    if any(report[key] != sha(path) for key, path in source_paths.items()):
        raise ValueError("IEEE v2 JVP signal audit source/artifact hash changed")
    if (report["status"] != "NEW_V2_BANK_SIGNAL_RATIOS_COMPLETE_GATE_STILL_FAIL" or
            report["centers_processed"] != 1024 or report["jvp_factorizations"] != 1024 or
            report["linear_rhs_actions"] != 8192 or report["physical_solver_calls"] != 0 or
            report["appendix_j_certificate"] is not False):
        raise ValueError("IEEE v2 JVP audit status or cost counts are inconsistent")
    with np.load(dataset, allow_pickle=False) as data:
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
    with np.load(geometry_path, allow_pickle=False) as arrays:
        centers, states, hutchinson = arrays["centers"], arrays["states"], arrays["hutchinson"]
        scores, valid = arrays["scores"], arrays["valid"]
    with np.load(vector_path, allow_pickle=False) as vectors:
        center_index = vectors["center_index"]
        energy, residual_rms = vectors["jvp_energy"], vectors["residual_rms"]
    if (not np.array_equal(center_index, np.arange(1024)) or
            energy.shape != (1024,) or residual_rms.shape != (1024,) or
            not np.isfinite(energy).all() or np.any(energy <= 0) or
            not np.isfinite(residual_rms).all()):
        raise ValueError("IEEE v2 JVP saved vectors are incomplete or invalid")
    meta = json.loads(meta_path.read_text())
    with ratio_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 8 or {row["target_family"] for row in rows} != {"rho", "pi"}:
        raise ValueError("IEEE v2 JVP ratio rows are incomplete")
    max_ratio_difference = 0.0
    for row in rows:
        family = row["target_family"]
        index = SCALES.index(float(meta[f"h_{family}"]))
        selected = SCALES.index(float(row["scale"]))
        if selected not in (index, index + 1):
            raise ValueError("signal ratio scale differs from selected adjacent pair")
        part = slice(0, 512) if row["split"] == "A" else slice(512, 1024)
        paired = valid[part, index].all(axis=1) & valid[part, index + 1].all(axis=1)
        numerator = float(np.mean(scores[part, selected, 0][paired]))
        denominator = float(np.mean(energy[part][paired]))
        ratio = numerator / (denominator + np.finfo(float).eps)
        if (int(row["paired_center_count"]) != int(paired.sum()) or
                not np.isclose(float(row["response_moment_trace"]), numerator, rtol=1e-12) or
                not np.isclose(float(row["standardized_jvp_rms_squared"]), denominator, rtol=1e-12) or
                str(ratio >= float(row["threshold"])) != row["pass"]):
            raise ValueError("IEEE v2 JVP ratio row differs from saved vectors/bank")
        max_ratio_difference = max(max_ratio_difference,
                                   abs(float(row["eta_nonlinear_response"]) - ratio))
    minima = {family: min(float(row["eta_nonlinear_response"]) for row in rows
                          if row["target_family"] == family) for family in ("rho", "pi")}
    if any(not np.isclose(minima[key], report["target_minima"][key], rtol=1e-12)
           for key in minima):
        raise ValueError("IEEE v2 JVP minimum ratio differs from summary")
    with supplement_path.open(newline="") as stream:
        supplement = {row["metric"]: row for row in csv.DictReader(stream)}
    if set(supplement) != {"eta_rho_min", "eta_alloc_min"}:
        raise ValueError("IEEE v2 JVP gate supplement is incomplete")
    for family, metric in (("rho", "eta_rho_min"), ("pi", "eta_alloc_min")):
        row = supplement[metric]
        if (not np.isclose(float(row["value"]), minima[family], rtol=1e-12) or
                row["threshold"] != ">=1e-08" or row["pass"] != "True" or
                row["source_sha256"] != sha(ratio_path) or
                row["status"] != "NEW_V2_BANK_DIAGNOSTIC_NOT_FULL_APPENDIX_J_CERTIFICATE" or
                int(row["sample_count"]) != 512):
            raise ValueError(f"IEEE v2 JVP gate supplement mismatch: {metric}")
    system = make_system("ieee118_acpf")
    max_energy_difference = 0.0
    for index in SPOT_CENTERS:
        full_jvp = solution_sensitivity_jvps(system, states[index], centers[index],
                                              q_scale * hutchinson[index])
        reduced = full_jvp[:, retained] / z_scale
        direct = float(np.mean(np.sum(reduced**2, axis=1)))
        max_energy_difference = max(max_energy_difference, abs(direct - energy[index]))
    if max_ratio_difference > 1e-14 or max_energy_difference > 1e-10:
        raise ValueError("IEEE v2 direct JVP or ratio recomputation differs")
    energy_difference_report = 0.0 if max_energy_difference < 1e-12 else max_energy_difference
    return {"status": "PASS_V2_JVP_VECTORS_RATIOS_AND_SPOT_CHECKS",
            "centers": 1024, "ratio_rows": 8, "direct_jvp_spot_checks": len(SPOT_CENTERS),
            "max_ratio_abs_difference": max_ratio_difference,
            "max_energy_abs_difference": energy_difference_report,
            "target_minima": minima,
            "all_signal_ratios_pass": all(row["pass"] == "True" for row in rows),
            "gate_status": "FAIL_NECESSARY_CRITERIA",
            "appendix_j_certificate": False,
            "source_status_sha256": sha(audit / "status.json"),
            "source_vectors_sha256": sha(vector_path),
            "source_ratios_sha256": sha(ratio_path),
            "source_gate_supplement_sha256": sha(supplement_path),
            "scope": "All saved vector/ratio rows and three fixed direct JVPs; not a full independent replay of every factorization."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.dataset, args.geometry, args.audit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
