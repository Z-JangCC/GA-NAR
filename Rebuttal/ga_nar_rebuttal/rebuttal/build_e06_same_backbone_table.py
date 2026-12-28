"""Aggregate verified operator-backbone E06 rows without crossing protocols."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from rebuttal.run_e06_same_backbone import ROOT, sha


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
VARIANTS = ("original", "physics", "generic")


def build(output: Path, table: Path):
    rows = []
    sources = {}
    for system in SYSTEMS:
        summary_path = ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_EVAL_V1" / system / "summary.json"
        verifier_path = ROOT / "audits" / f"gypj_e06_same_backbone_{'ieee' if system == 'ieee118_acpf' else 'kuramoto' if system == 'kuramoto64' else 'heat'}_verification_v1.json"
        summary = json.loads(summary_path.read_text())
        verified = json.loads(verifier_path.read_text())
        if (verified["jobs"] != 9 or
                verified["max_prediction_spot_abs_error"] > 2e-8 or
                not verified["same_backbone_and_equal_adapter_capacity"] or
                verified["test_or_holdout_used_for_selection"]):
            raise ValueError(f"unverified same-backbone matrix: {system}")
        sources[system] = {"summary_sha256": sha(summary_path),
                           "verifier_sha256": sha(verifier_path)}
        adapter_metrics_root = (ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_KURAMOTO_V1"
                                if system == "kuramoto64" else
                                ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_V1" / system)
        by_variant = {variant: [row for row in summary["rows"]
                                if row["variant"] == variant]
                      for variant in VARIANTS}
        if any({row["seed"] for row in group} != {0, 1, 2}
               for group in by_variant.values()):
            raise ValueError("not all paired seeds are present")
        original = {row["seed"]: row for row in by_variant["original"]}
        generic = {row["seed"]: row for row in by_variant["generic"]}
        kuramoto_backbone_count = None
        if system == "kuramoto64":
            from rebuttal.run_e06_same_backbone_kuramoto import arrays, model
            _, _, _, _, projector = arrays()
            backbone = model(0, projector).backbone
            kuramoto_backbone_count = sum(p.numel() for p in backbone.parameters())
        for variant in VARIANTS:
            group = sorted(by_variant[variant], key=lambda row: row["seed"])
            training_seconds = []
            for row in group:
                if variant == "original":
                    continue
                metrics_path = adapter_metrics_root / variant / str(row["seed"]) / "metrics.json"
                metrics = json.loads(metrics_path.read_text())
                if metrics["checkpoint_sha256"] != row["checkpoint_sha256"]:
                    raise ValueError("training result differs from evaluated checkpoint")
                training_seconds.append(metrics["training_wall_sec"])
            rows.append({"system": system,
                         "backbone": "FNO+frozen_PM_anchor" if system == "nonlinear_heat_fem"
                                     else "paired_DeepONet+frozen_PM_anchor" if system == "kuramoto64"
                                     else "discrete_node_DeepONet",
                         "variant": variant,
                         "seed_count": 3,
                         "mse_mean": statistics.mean(row["standardized_test_mse"] for row in group),
                         "mse_sample_sd": statistics.stdev(row["standardized_test_mse"] for row in group),
                         "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                         "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                         "total_real_parameters": (group[0].get("total_real_parameters")
                                                   if system != "kuramoto64" else
                                                   kuramoto_backbone_count +
                                                   group[0]["trainable_adapter_parameters"]),
                         "trainable_adapter_parameters": group[0]["trainable_adapter_parameters"],
                         "mean_adapter_train_seconds": (statistics.mean(training_seconds)
                                                        if training_seconds else None),
                         "mse_win_count_vs_original": (sum(row["standardized_test_mse"] <
                                                           original[row["seed"]]["standardized_test_mse"]
                                                           for row in group) if variant != "original" else None),
                         "mse_win_count_vs_generic": (sum(row["standardized_test_mse"] <
                                                          generic[row["seed"]]["standardized_test_mse"]
                                                          for row in group) if variant == "physics" else None),
                         "new_solver_calls_during_adapter_training": 0,
                         "geometry_gate_certified": False})
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = ("system", "backbone", "variant", "seed_count", "mse_mean",
               "mse_sample_sd", "residual_mean", "residual_sample_sd",
               "total_real_parameters", "trainable_adapter_parameters",
               "mean_adapter_train_seconds", "mse_win_count_vs_original",
               "mse_win_count_vs_generic", "new_solver_calls_during_adapter_training",
               "geometry_gate_certified")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_E06_SAME_BACKBONE_THREE_SYSTEM_SUMMARY",
              "systems": list(SYSTEMS), "variants": list(VARIANTS),
              "summary_rows": len(rows), "source_audits": sources,
              "result_table_sha256": sha(table),
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "paper_faithful_final_result": False,
              "scope": "Every paired contrast holds the pretrained operator backbone fixed. Physics and generic adapters have identical topology, trainable capacity and training budget. Original backbone has fewer trainable parameters; no physical-origin attribution follows without beating the generic control. Offline geometry-construction cost is separate from the zero new solver calls during adapter fitting."}
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.out.resolve(), args.table.resolve())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
