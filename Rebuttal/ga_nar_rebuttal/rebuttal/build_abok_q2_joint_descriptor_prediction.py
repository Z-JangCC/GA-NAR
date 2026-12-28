"""Join common-input descriptor changes to the active model outcome by bank."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root: Path, output: Path, table: Path) -> dict:
    root, output, table = root.resolve(), output.resolve(), table.resolve()
    lock_path = root / "configs/abok_q2_shared_probe_descriptor_v1.json"
    lock = json.loads(lock_path.read_text())
    bank_path = root / "audits/abok_q2_active_bank_mean_sd.json"
    bank_audit = json.loads(bank_path.read_text())
    if bank_audit["bank_count"] != 9 or not bank_audit["all_bank_mean_dual_metric_gains"]:
        raise ValueError("Active prediction outcomes incomplete")
    sources = {"lock": sha(lock_path), "active_bank_sd": sha(bank_path),
               "code": sha(Path(__file__))}
    rows = []
    for system in lock["systems"]:
        folder = root / "rebuttal_runs/ABOK_Q2_SHARED_PROBE_DESCRIPTOR_V1" / system
        summary_path, arrays_path = folder / "summary.json", folder / "probes.npz"
        summary = json.loads(summary_path.read_text())
        if (summary["system"] != system or summary["probe_count"] != lock["probe_count"] or
                not summary["train_only_and_disjoint_from_all_centers"] or
                summary["config_sha256"] != sha(lock_path) or
                summary["source_sha256"]["common_probe_arrays"] != sha(arrays_path) or
                len(summary["pairs"]) != 3):
            raise ValueError(f"Shared-probe source incomplete: {system}")
        with np.load(arrays_path, allow_pickle=False) as saved:
            indices, scores = saved["indices"], saved["scores"]
            if (len(indices) != 16 or scores.shape != (16, 8) or
                    not np.isfinite(scores).all() or
                    hashlib.sha256(indices.tobytes()).hexdigest() != summary["probe_index_sha256"]):
                raise ValueError(f"Shared-probe arrays differ: {system}")
            for pair in summary["pairs"]:
                left, right = pair["bank_a"], pair["bank_b"]
                rho_left, rho_right = saved[f"rho_{left}"], saved[f"rho_{right}"]
                pi_left, pi_right = saved[f"pi_{left}"], saved[f"pi_{right}"]
                rho_rmse = float(np.sqrt(np.mean((rho_left - rho_right) ** 2)))
                pi_rmse = float(np.sqrt(np.mean((pi_left - pi_right) ** 2)))
                if (abs(rho_rmse - pair["rho_rmse_common_probe"]) > 1e-12 or
                        abs(pi_rmse - pair["pi_rmse_common_probe"]) > 1e-12):
                    raise ValueError(f"Shared rho/pi RMSE differs: {system}/{left}/{right}")
        sources[f"summary/{system}"] = sha(summary_path)
        sources[f"probes/{system}"] = sha(arrays_path)
        for bank in lock["bank_seeds"]:
            neighbors = [pair for pair in summary["pairs"]
                         if bank in (pair["bank_a"], pair["bank_b"])]
            outcome = next(row for row in bank_audit["rows"]
                           if row["system"] == system and row["bank_seed"] == bank)
            if len(neighbors) != 2:
                raise ValueError(f"Bank has missing pair diagnostics: {system}/{bank}")
            rows.append({"system": system, "bank_seed": bank,
                         "center_count": outcome["center_count"],
                         "rank": outcome["rank"],
                         "common_train_probe_count": summary["probe_count"],
                         "mean_overlap_with_other_banks": statistics.mean(
                             pair["projector_overlap_min_rank"] for pair in neighbors),
                         "mean_rho_rmse_with_other_banks": statistics.mean(
                             pair["rho_rmse_common_probe"] for pair in neighbors),
                         "mean_pi_rmse_with_other_banks": statistics.mean(
                             pair["pi_rmse_common_probe"] for pair in neighbors),
                         "active_test_mse_mean": outcome["mse_std_mean"],
                         "active_test_mse_sample_sd": outcome["mse_std_sample_sd"],
                         "active_physical_residual_mean": outcome["physical_residual_mean_mean"],
                         "active_physical_residual_sample_sd": outcome["physical_residual_mean_sample_sd"],
                         "paired_mse_gain_mean_pct": outcome["mse_paired_gain_mean_pct"],
                         "paired_mse_gain_sample_sd_pct": outcome["mse_paired_gain_sample_sd_pct"],
                         "paired_residual_gain_mean_pct": outcome["residual_paired_gain_mean_pct"],
                         "paired_residual_gain_sample_sd_pct": outcome["residual_paired_gain_sample_sd_pct"]})
    if len(rows) != 9:
        raise ValueError("Joint descriptor-prediction table incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_Q2_NINE_BANK_COMMON_PROBE_DESCRIPTOR_PREDICTION_JOIN",
              "rows": rows, "probe_count_per_system": 16,
              "all_bank_mean_dual_metric_gains": all(
                  row["paired_mse_gain_mean_pct"] > 0 and row["paired_residual_gain_mean_pct"] > 0
                  for row in rows),
              "source_sha256": {**sources, "table": sha(table)},
              "claim_boundary": "Projector overlap uses trace(PaPb)/min(rank); rho/pi RMSE use the same 16 train-only physical probe inputs, disjoint from all center banks. Each bank outcome is mean and sample SD across three paired training seeds. Low overlap does not certify the original Appendix J gate."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root, args.out, args.table)
    print(json.dumps({"status": report["status"], "rows": len(report["rows"])}))


if __name__ == "__main__":
    main()
