"""Rebuild source-bound ABok Q2/Q3 comparison tables with baseline and SD."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}g}"


def mean_sd(values: list[float], digits: int = 3) -> str:
    return f"{fmt(statistics.mean(values), digits)}±{fmt(statistics.stdev(values), digits)}"


def build(root: Path, output: Path) -> None:
    q2_path = root / "audits/abok_q2_active_bank_mean_sd.json"
    q2_joint_path = root / "audits/abok_q2_joint_descriptor_prediction.json"
    q3_path = root / "audits/abok_q3_complete_ledger.json"
    wall_path = root / "audits/abok_q3_wall_near_capacity.json"
    kur_path = root / "audits/abok_q3_kuramoto_equal_wall_verification.json"
    q2 = json.loads(q2_path.read_text())
    joint = json.loads(q2_joint_path.read_text())
    q3 = json.loads(q3_path.read_text())
    wall = json.loads(wall_path.read_text())
    kur = json.loads(kur_path.read_text())
    if (len(q2["rows"]) != 9 or len(joint["rows"]) != 9 or
            len(q3["rows"]) != 3 or len(wall["rows"]) != 6 or
            len(kur["pairs"]) != 3):
        raise ValueError("Q2/Q3 sources incomplete")
    names = {"ieee118_acpf": "IEEE-118/ReLU",
             "kuramoto64": "Kuramoto-64/ReLU",
             "nonlinear_heat_fem": "Heat FEM/Softplus"}
    lines = ["# ABok Q2/Q3 expanded result tables", "",
             "Source-bound supplement to the 5000-character response. All results below are from",
             "the prespecified banks and seeds; `±` is the sample SD across three training seeds.",
             "", "## Q2: independently resampled centers", "",
             "Fixed within each system: supervised train/validation/test split, PM warm starts,",
             "architecture, four response scales, 8 response directions, 8 allocation directions,",
             "8 Hutchinson probes and the validation-only checkpoint rule. Bank IDs 101/202/303",
             "were sampled independently from the training split. Projector overlap and rho/pi",
             "RMSE compare each bank to the other two on 16 shared train-only probes.", "",
             "| System | Bank | Centers/rank | P overlap | rho RMSE | pi RMSE | PM MSE | Active MSE | Paired MSE gain (%) | PM residual | Active residual | Paired residual gain (%) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    joint_by_key = {(row["system"], row["bank_seed"]): row for row in joint["rows"]}
    for row in q2["rows"]:
        linked = joint_by_key[row["system"], row["bank_seed"]]
        parts = [names[row["system"]], str(row["bank_seed"]),
                 f"{row['center_count']}/{row['rank']}",
                 fmt(linked["mean_overlap_with_other_banks"]),
                 fmt(linked["mean_rho_rmse_with_other_banks"]),
                 fmt(linked["mean_pi_rmse_with_other_banks"]),
                 f"{fmt(row['pm_mse_std_mean'], 6)}±{fmt(row['pm_mse_std_sample_sd'], 3)}",
                 f"{fmt(row['mse_std_mean'], 6)}±{fmt(row['mse_std_sample_sd'], 3)}",
                 f"{fmt(row['mse_paired_gain_mean_pct'])}±{fmt(row['mse_paired_gain_sample_sd_pct'])}",
                 f"{fmt(row['pm_physical_residual_mean_mean'], 6)}±{fmt(row['pm_physical_residual_mean_sample_sd'], 3)}",
                 f"{fmt(row['physical_residual_mean_mean'], 6)}±{fmt(row['physical_residual_mean_sample_sd'], 3)}",
                 f"{fmt(row['residual_paired_gain_mean_pct'])}±{fmt(row['residual_paired_gain_sample_sd_pct'])}"]
        lines.append("| " + " | ".join(parts) + " |")
    lines.extend(["", "MSE improves for all 27 paired runs. Residual improves for 20/27 individual",
                  "runs and for all nine bank means. The bank is the outer center-resampling unit;",
                  "three training seeds within a bank do not create three independent banks.",
                  "The active model freezes a seed-matched PM backbone and uses a 200-epoch cap.",
                  "The submitted 400-epoch Full cohort and original Appendix J gate are separate.",
                  "", "## Q3: construction cost and extra labels", "",
                  "The comparison axis is same-host measured fresh construction/label-generation",
                  "wall time. Stage time adds incremental model training and excludes the shared",
                  "PM pretraining. G is the geometry model; L is the capacity-matched extra-label",
                  "model. MSE and residual are mean±sample SD across three paired seeds.", "",
                  "| System | Centers | Geometry s | Base labels: N/s | Extra labels: N/s | Geometry calls/JVP/RHS | Stage G/L s | Test MSE G/L | Residual G/L |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    wall_by_system = {system: [row for row in wall["rows"] if row["system"] == system]
                      for system in ("ieee118_acpf", "nonlinear_heat_fem")}
    for row in q3["rows"]:
        system = row["system"]
        if system == "kuramoto64":
            seeds = kur["pairs"]
            gm, lm = [r["geometry_mse"] for r in seeds], [r["labels_mse"] for r in seeds]
            gr, lr = [r["geometry_residual"] for r in seeds], [r["labels_residual"] for r in seeds]
        else:
            seeds = wall_by_system[system]
            gm, lm = [r["geometry_mse"] for r in seeds], [r["capacity_mse"] for r in seeds]
            gr, lr = [r["geometry_residual"] for r in seeds], [r["capacity_residual"] for r in seeds]
        for values, expected in ((gm, row["geometry_mse_mean"]), (lm, row["labels_mse_mean"]),
                                 (gr, row["geometry_residual_mean"]),
                                 (lr, row["labels_residual_mean"])):
            if abs(statistics.mean(values) - expected) > max(1e-12, abs(expected) * 1e-8):
                raise ValueError(f"Q3 seed mean differs from ledger: {system}")
        parts = [names[system], str(row["geometry_centers"]),
                 f"{row['geometry_construction_sec']:.2f}",
                 f"{row['base_training_labels']:,}/{row['base_label_generation_sec']:.2f}",
                 f"{row['extra_label_count']:,}/{row['extra_label_generation_sec']:.2f}",
                 f"{row['nominal_continuation_solver_calls']:,}/"
                 f"{row['jvp_factorizations']:,}/{row['linear_rhs_actions']:,}",
                 f"{row['geometry_stage_sec']:.2f}/{row['labels_stage_sec']:.2f}",
                 f"{mean_sd(gm)}/{mean_sd(lm)}", f"{mean_sd(gr)}/{mean_sd(lr)}"]
        lines.append("| " + " | ".join(parts) + " |")
    lines.extend(["", "The nominal continuation/JVP/RHS counts describe geometry only;",
                  "equal wall time is not equal physical-operation count. IEEE uses a compatible",
                  "180-output construction proxy. Kuramoto extra labels use an exact inverse",
                  "construction and one full pass over 3.65 million labels, while geometry uses",
                  "up to 200 epochs. The Q3 model comparison is a legacy geometry correction,",
                  "not the active Eq. (11) path tested in Q2. The separate equal-nominal-call",
                  "IEEE/Heat sensitivity must be retained when discussing cost robustness.", "",
                  "## Provenance", ""])
    for path in (q2_path, q2_joint_path, q3_path, wall_path, kur_path):
        lines.append(f"- `{path.relative_to(root)}` SHA-256 `{sha(path)}`")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.root.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
