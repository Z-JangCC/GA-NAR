"""Build the unified four-activation table with physical-DRS response metrics."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from rebuttal.build_lrkz_common_grid_v80_table import LABELS, fmt
from rebuttal.build_lrkz_unified_physics_v82_table import gain
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


METRICS = ("mean_residual", "residual_p95",
           "residual_worst_decile_mean", "drs_curvature_rmse",
           "complement_curvature_rmse")


def build(root: Path, output: Path, metadata: Path,
          seed_csv: Path) -> dict:
    v85_path = root / "rebuttal_runs/LRKZ_FOUR_ACTIVATION_EVAL_V85/summary.json"
    v86_path = root / "rebuttal_runs/LRKZ_DRS_RESPONSE_EVAL_V86/summary.json"
    v85_audit_path = root / "audits/lrkz_four_activation_v85_holdout_verification.json"
    v86_audit_path = root / "audits/lrkz_drs_response_v86_verification.json"
    config_path = root / "configs/lrkz_four_activation_grid_v85.json"
    v85, v86 = (json.loads(path.read_text()) for path in (v85_path, v86_path))
    audit85, audit86 = (json.loads(path.read_text()) for path in
                        (v85_audit_path, v86_audit_path))
    config = json.loads(config_path.read_text())
    if (v85["status"] != "LRKZ_V85_TEN_SYSTEM_FOUR_ACTIVATION_HOLDOUT_COMPLETE" or
            v86["status"] != "LRKZ_V86_PHYSICAL_DRS_RESPONSE_FIDELITY_COMPLETE" or
            v85["models"] != 360 or v86["models"] != 360 or
            audit85["status"] != "PASS_LRKZ_V85_360_MODEL_VECTOR_AND_EQUATION_REPLAY" or
            audit86["status"] != "PASS_LRKZ_V86_360_PHYSICAL_DRS_RESPONSE_REPLAYS" or
            audit85["source_hashes"]["evaluation"] != sha(v85_path) or
            audit86["source_hashes"]["evaluation"] != sha(v86_path) or
            config["activations"] != ["relu", "gelu", "softplus", "swiglu"]):
        raise ValueError("V87 requires both independently replayed 360-model matrices")
    mean = {row["system"]: row for row in v85["system_summaries"]}
    physical = {(row["system"], row["variant"]): row
                for row in v86["system_summaries"]}
    per_setting = {(row["system"], row["activation"], row["variant"]): row
                   for row in v86["setting_summaries"]}
    if len(mean) != 10 or len(physical) != 30 or len(per_setting) != 120:
        raise ValueError("V87 setting/system rows missing")
    lines = ["# LrKz V87: one ten-system four-activation physical-origin matrix", "",
             "ReLU, GELU, Softplus and SwiGLU are evaluated on every system, with "
             "three paired seeds and 512 new solver inputs/system. Each row averages "
             "the four activation means; within-setting P/R/U capacity and budget match. "
             "Original systems use 400 epochs and extensions 250. P/R/U are raw mean "
             "equation residuals divided by sqrt(state dimension). Every gain column "
             "is 100*(min(R,U)-P)/min(R,U) for its lower-is-better metric. Negative "
             "values remain visible. DRS curvature is standardized finite-scale "
             "response RMSE along the train-derived physical DRS directions; "
             "the complement uses orthogonal directions and the same solver targets.", "",
             "| System | P physical | R random | U uniform | Mean gain | P95 gain | Worst-10% gain | DRS gain | Complement gain |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows, positive = [], {metric: 0 for metric in METRICS}
    for system in config["systems"]:
        aggregate = mean[system]["by_variant"]
        p, r, u = (aggregate[variant]["residual_mean"]
                   for variant in config["variants"])
        raw, gains = {}, {}
        for metric in METRICS:
            if metric == "mean_residual":
                values = (p, r, u)
            else:
                values = tuple(physical[(system, variant)][metric]
                               for variant in config["variants"])
            raw[metric] = dict(zip(config["variants"], values))
            gains[metric] = gain(*values)
            positive[metric] += gains[metric] > 0
        lines.append(f"| {LABELS[system]} | {fmt(p)} | {fmt(r)} | {fmt(u)} | " +
                     " | ".join(f"{gains[metric]:+.2f}%" for metric in METRICS) + " |")
        rows.append({"system": system, "label": LABELS[system],
                     "activations": config["activations"],
                     "raw_metrics": raw, "gain_pct": gains})
    lines.extend(["", "## Physical-DRS directional response by activation", "",
                  "| System | Activation | P DRS RMSE | R DRS RMSE | U DRS RMSE | P complement RMSE | R complement RMSE | U complement RMSE |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"])
    wins = {"drs_vs_R": 0, "drs_vs_U": 0,
            "complement_vs_R": 0, "complement_vs_U": 0}
    for system in config["systems"]:
        for activation in config["activations"]:
            scores = [per_setting[(system, activation, variant)]
                      for variant in config["variants"]]
            p, r, u = scores
            wins["drs_vs_R"] += p["drs_curvature_rmse"] < r["drs_curvature_rmse"]
            wins["drs_vs_U"] += p["drs_curvature_rmse"] < u["drs_curvature_rmse"]
            wins["complement_vs_R"] += (
                p["complement_curvature_rmse"] < r["complement_curvature_rmse"])
            wins["complement_vs_U"] += (
                p["complement_curvature_rmse"] < u["complement_curvature_rmse"])
            lines.append(f"| {LABELS[system]} | {activation} | " +
                         " | ".join(fmt(item["drs_curvature_rmse"]) for item in scores) +
                         " | " + " | ".join(fmt(item["complement_curvature_rmse"])
                                           for item in scores) + " |")
    lines.extend(["", f"DRS response setting wins: P vs R {wins['drs_vs_R']}/40; "
                  f"P vs U {wins['drs_vs_U']}/40. Complement setting wins: "
                  f"P vs R {wins['complement_vs_R']}/40; "
                  f"P vs U {wins['complement_vs_U']}/40.", "",
                  "ReLU gates change slope at activation boundaries. A centered "
                  "second difference may cross one, making its curvature score "
                  "more probe-scale sensitive than the smoother activations. "
                  "This does not erase ReLU outcomes or establish equation "
                  "consistency by itself; the DRS-perturbed equation residual "
                  "is reported separately under the V88/V89 protocol.", "",
                  "The full [V85 residual/MSE matrix](result_tables/lrkz_four_activation_v85.md) "
                  "and 360-row model metric CSV retain all activation and seed outcomes. "
                  "The finite-scale DRS metric is an evaluation-only directional "
                  "curvature proxy, not the complete NRGD response operator or a "
                  "test-time feature supplied to the model.", ""])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines))
    source_rows = {(r["system"], r["activation"], r["variant"], r["seed"]): r
                   for r in v85["rows"]}
    fields = ["system", "activation", "variant", "seed", "cohort",
              "mean_residual", "mse_std", "residual_p95",
              "residual_worst_decile_mean", "drs_curvature_rmse",
              "complement_curvature_rmse", "checkpoint_sha256",
              "curvature_vector_sha256"]
    seed_csv.parent.mkdir(parents=True, exist_ok=True)
    with seed_csv.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in v86["rows"]:
            key = row["system"], row["activation"], row["variant"], row["seed"]
            if row["checkpoint_sha256"] != source_rows[key]["checkpoint_sha256"]:
                raise ValueError(f"V87 checkpoint mismatch: {key}")
            writer.writerow({field: row[field] for field in fields})
    report = {"status": "LRKZ_V87_ONE_TEN_SYSTEM_FOUR_ACTIVATION_DRS_TABLE",
              "systems": 10, "settings": 40, "models": 360,
              "activations": config["activations"],
              "rows": rows, "positive_gain_systems": positive,
              "setting_wins": wins,
              "source_hashes": {"v85_evaluation": sha(v85_path),
                                "v86_evaluation": sha(v86_path),
                                "v85_verification": sha(v85_audit_path),
                                "v86_verification": sha(v86_audit_path),
                                "markdown": sha(output),
                                "seed_csv": sha(seed_csv),
                                "builder": sha(Path(__file__))}}
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("root", "out", "metadata", "csv"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.out.resolve(),
                   args.metadata.resolve(), args.csv.resolve())
    print(json.dumps({"status": result["status"],
                      "positive_gain_systems": result["positive_gain_systems"]}, indent=2))


if __name__ == "__main__":
    main()
