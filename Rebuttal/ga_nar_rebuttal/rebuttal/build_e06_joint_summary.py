"""Build the joint same-backbone operator table from replayed seed vectors."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from rebuttal.run_e06_joint_operator import ROOT, MODES, SEEDS, SYSTEMS, sha


def build(output: Path, table: Path):
    rows = []
    sources = {}
    for system in SYSTEMS:
        summary_path = ROOT / "rebuttal_runs/E06_GYPJ_JOINT_EVAL_V1" / system / "summary.json"
        verifier_path = ROOT / "audits" / f"gypj_e06_joint_{system}_holdout_verification_v1.json"
        summary = json.loads(summary_path.read_text())
        verification = json.loads(verifier_path.read_text())
        if (verification["status"] != "PASS_E06_JOINT_OPERATOR_HOLDOUT_CHECKPOINT_REPLAY" or
                verification["jobs"] != 9 or
                verification["max_prediction_spot_abs_error"] > 2e-8 or
                summary["test_or_holdout_used_for_selection"] or
                not summary["identical_initial_operator_backbone_per_seed"] or
                not summary["physics_generic_adapter_capacity_equal"]):
            raise ValueError(f"unverified joint operator matrix: {system}")
        sources[system] = {"evaluation_sha256": sha(summary_path),
                           "verifier_sha256": sha(verifier_path)}
        base = {r["seed"]: r for r in summary["rows"] if r["mode"] == "original"}
        control = {r["seed"]: r for r in summary["rows"] if r["mode"] == "generic"}
        for mode in MODES:
            group = sorted((r for r in summary["rows"] if r["mode"] == mode),
                           key=lambda r: r["seed"])
            if [r["seed"] for r in group] != list(SEEDS):
                raise ValueError("missing paired seed")
            rows.append({"system": system,
                         "backbone": "FNO_plus_common_PM_anchor" if system == "nonlinear_heat_fem"
                                     else "DeepONet_plus_common_PM_anchor" if system == "kuramoto64"
                                     else "discrete_node_DeepONet",
                         "mode": mode, "seed_count": len(group),
                         "mse_mean": statistics.mean(r["standardized_mse"] for r in group),
                         "mse_sample_sd": statistics.stdev(r["standardized_mse"] for r in group),
                         "residual_mean": statistics.mean(r["physical_residual_mean"] for r in group),
                         "residual_sample_sd": statistics.stdev(r["physical_residual_mean"] for r in group),
                         "trainable_real_parameters": group[0]["trainable_parameters"],
                         "mean_training_wall_seconds": statistics.mean(r["training_wall_sec"] for r in group),
                         "mse_wins_vs_original": (sum(r["standardized_mse"] <
                                                     base[r["seed"]]["standardized_mse"] for r in group)
                                                  if mode != "original" else None),
                         "mse_wins_vs_generic": (sum(r["standardized_mse"] <
                                                    control[r["seed"]]["standardized_mse"] for r in group)
                                                 if mode == "physics" else None),
                         "new_solver_calls_during_training": 0,
                         "geometry_gate_certified": False})
    table.parent.mkdir(parents=True, exist_ok=True)
    columns = ("system", "backbone", "mode", "seed_count", "mse_mean",
               "mse_sample_sd", "residual_mean", "residual_sample_sd",
               "trainable_real_parameters", "mean_training_wall_seconds",
               "mse_wins_vs_original", "mse_wins_vs_generic",
               "new_solver_calls_during_training", "geometry_gate_certified")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    result = {"status": "PASS_E06_JOINT_SAME_BACKBONE_THREE_SYSTEM_TABLE",
              "systems": list(SYSTEMS), "modes": list(MODES),
              "summary_rows": len(rows), "source_audits": sources,
              "result_table_sha256": sha(table),
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "scope": "Joint training of identical operator-backbone architectures and paired initial weights. Physical and generic augmented models have identical total trainable counts and optimizer budget; original operator has fewer parameters. Earlier frozen-backbone plug-in data remain a separate protocol."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.out.resolve(), args.table.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "summary_rows")}, indent=2))


if __name__ == "__main__":
    main()
