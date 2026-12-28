"""Render all seven independent-holdout Q4 comparisons from verified V24 data."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root: Path) -> tuple[list[dict], dict]:
    eval_path = root / "rebuttal_runs/LRKZ_H7_HOLDOUT_EVAL_V24/summary.json"
    verification_path = root / "audits/lrkz_h7_v24_holdout_verification.json"
    evaluated = json.loads(eval_path.read_text())
    verified = json.loads(verification_path.read_text())
    if (evaluated["status"] != "LRKZ_H7_V24_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED" or
            verified["status"] != "PASS_LRKZ_H7_V24_63_FROZEN_MODELS_INDEPENDENT_HOLDOUT" or
            verified["source_hashes"]["evaluation_summary"] != sha(eval_path) or
            evaluated["models"] != 63 or verified["models"] != 63):
        raise ValueError("V24 independent holdout lacks complete verification")
    by_group = {(r["system"], r["activation"], r["variant"]): r
                for r in evaluated["summaries"]}
    settings = sorted({(r["system"], r["activation"]) for r in evaluated["summaries"]})
    if len(by_group) != 21 or len(settings) != 7:
        raise ValueError("V24 summary is not 7 settings by 3 variants")
    rows = []
    for system, activation in settings:
        groups = {variant: by_group[(system, activation, variant)] for variant in
                  ("physics_true", "projector_random", "allocation_uniform")}
        row = {"system": system, "activation": activation, "seeds": "0;1;2"}
        for variant, source in groups.items():
            row[f"{variant}_mse_mean"] = source["mse_mean"]
            row[f"{variant}_mse_sample_sd"] = source["mse_sample_sd"]
            row[f"{variant}_residual_mean"] = source["residual_mean"]
            row[f"{variant}_residual_sample_sd"] = source["residual_sample_sd"]
        for variant in ("projector_random", "allocation_uniform"):
            paired = [r for r in evaluated["paired"] if
                      (r["system"], r["activation"], r["comparator"]) ==
                      (system, activation, variant)]
            if len(paired) != 3:
                raise ValueError("V24 paired seed coverage incomplete")
            mse = [r["comparator_minus_physical_mse"] for r in paired]
            residual = [r["comparator_minus_physical_residual"] for r in paired]
            row[f"{variant}_minus_physical_mse_mean"] = statistics.mean(mse)
            row[f"{variant}_minus_physical_mse_sample_sd"] = statistics.stdev(mse)
            row[f"{variant}_minus_physical_residual_mean"] = statistics.mean(residual)
            row[f"{variant}_minus_physical_residual_sample_sd"] = statistics.stdev(residual)
            row[f"physical_mse_seed_wins_vs_{variant}"] = sum(value > 0 for value in mse)
            row[f"physical_residual_seed_wins_vs_{variant}"] = sum(value > 0 for value in residual)
        rows.append(row)
    return rows, {"status": "LRKZ_H7_V24_COMPLETE_INDEPENDENT_HOLDOUT_TABLE",
                  "settings": 7, "model_runs": 63,
                  "comparisons": verified["comparisons"],
                  "evaluation_summary_sha256": sha(eval_path),
                  "verification_sha256": sha(verification_path),
                  "appendix_j_certified": False,
                  "claim_boundary": "Independent holdout of frozen V21 checkpoints. All 7 settings and 3 seeds retained; no holdout-based model selection. Mean cell wins are descriptive, not a significance claim."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, report = build(args.root.resolve())
    label = {"ieee118_acpf": "IEEE-118", "kuramoto64": "Kuramoto-64",
             "nonlinear_heat_fem": "Heat FEM"}
    lines = ["# LrKz Q4: independent real-solver holdout after 400 epochs", "",
             "Frozen V23 checkpoints evaluated on 1000 new physical inputs per system. Three paired seeds per setting. Lower is better.",
             "", "| Setting | Physical MSE | Random MSE | Uniform MSE | Physical residual | Random residual | Uniform residual |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        name = f"{label[row['system']]} / {row['activation']}"
        lines.append(f"| {name} | {row['physics_true_mse_mean']:.6g} | "
                     f"{row['projector_random_mse_mean']:.6g} | "
                     f"{row['allocation_uniform_mse_mean']:.6g} | "
                     f"{row['physics_true_residual_mean']:.6g} | "
                     f"{row['projector_random_residual_mean']:.6g} | "
                     f"{row['allocation_uniform_residual_mean']:.6g} |")
    random = report["comparisons"]["projector_random"]
    uniform = report["comparisons"]["allocation_uniform"]
    lines += ["", "Physical residual is mean raw governing-equation L2 residual divided by sqrt(state dimension). Full seed-level metrics, sample SDs and paired differences are in the verified JSON source.",
              "", (f"Physical mean-cell wins versus random: residual {random['physical_residual_mean_cell_wins']}/7, "
                   f"MSE {random['physical_mse_mean_cell_wins']}/7. Versus uniform pi: residual "
                   f"{uniform['physical_residual_mean_cell_wins']}/7, MSE {uniform['physical_mse_mean_cell_wins']}/7. "
                   f"Seed wins versus random: residual {random['physical_residual_seed_wins']}/21, "
                   f"MSE {random['physical_mse_seed_wins']}/21. Versus uniform: residual "
                   f"{uniform['physical_residual_seed_wins']}/21, MSE {uniform['physical_mse_seed_wins']}/21."),
              "", "This is independent validation of the revised 400-epoch active-GANR protocol. Its training budget matches the submitted maximum, but target estimator and model path differ. It does not certify the submitted Appendix J gate or the original Appendix H results.", ""]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines))
    report["table_sha256"] = sha(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "settings": report["settings"]}, indent=2))


if __name__ == "__main__":
    main()
