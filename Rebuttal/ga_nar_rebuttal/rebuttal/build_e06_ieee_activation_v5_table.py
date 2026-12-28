"""Summarize the verified same-DeepONet activation comparison."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.evaluate_e06_ieee_activation_sweep_v5 import (
    ACTIVATIONS, HOLDOUT, LABELS, MODES, ROOT, SUITE, VALIDATION)
from rebuttal.run_e06_joint_operator import sha


SUMMARY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_EVAL_V5/summary.json"
VERIFIER = ROOT / "audits/gypj_e06_ieee_activation_v5_holdout_verification.json"


def build(output: Path, table: Path):
    summary = json.loads(SUMMARY.read_text())
    verifier = json.loads(VERIFIER.read_text())
    validation = json.loads(VALIDATION.read_text())
    if (summary["status"] != "E06_IEEE_ACTIVATION_V5_PHYSICAL_HOLDOUT_EVALUATED_EXPLORATORY" or
            verifier["status"] != "PASS_E06_IEEE_ACTIVATION_V5_HOLDOUT_REPLAY" or
            verifier["source_hashes"]["evaluation"] != sha(SUMMARY) or
            verifier["source_hashes"]["labels"] != sha(LABELS) or
            validation["source_hashes"]["suite"] != sha(SUITE) or
            validation["source_hashes"]["holdout_lock"] != sha(HOLDOUT) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("unverified activation matrix")
    rows = []
    for activation in ACTIVATIONS:
        paired = [row for row in summary["paired"] if row["activation"] == activation]
        for mode in MODES:
            result = summary["summaries"][activation][mode]
            rows.append({"system": "ieee118_acpf", "backbone": "discrete_node_DeepONet",
                         "activation": activation, "mode": mode,
                         "supervised_train_labels": 2000,
                         "geometry_center_states_in_supervised_subset": 1024,
                         "trainable_parameters": result["trainable_parameters"],
                         "mse_mean": result["mse_mean"],
                         "mse_sample_sd": result["mse_sample_sd"],
                         "residual_mean": result["residual_mean"],
                         "residual_sample_sd": result["residual_sample_sd"],
                         "training_wall_sec_mean": result["training_wall_sec_mean"],
                         "physics_mse_wins_vs_original":
                             sum(row["physics_minus_original_mse"] < 0 for row in paired)
                             if mode == "physics" else "",
                         "physics_mse_wins_vs_noaux":
                             sum(row["physics_minus_noaux_mse"] < 0 for row in paired)
                             if mode == "physics" else "",
                         "validation_selected_original_activation":
                             validation["validation_selected_original_activation"]})
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_E06_IEEE_SAME_DEEPONET_ACTIVATION_TABLE",
              "rows": len(rows), "holdout_count": summary["holdout_count"],
              "validation_selected_original_activation":
                  validation["validation_selected_original_activation"],
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "source_hashes": {"suite": sha(SUITE), "validation": sha(VALIDATION),
                                "summary": sha(SUMMARY), "verifier": sha(VERIFIER),
                                "table": sha(table), "builder": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.out.resolve(), args.table.resolve())
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
