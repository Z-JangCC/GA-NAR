"""Verify exploratory E04-R model MSE artifacts by bank and train seed."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
BANK_SEEDS = (101, 202, 303)
TRAIN_SEEDS = (0, 1, 2)
STATUS = "PASS_27_EXPLORATORY_E04_R_MSE_NOT_PAPER_CLAIM"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, output: Path, overlap_path: Path, residual_path: Path) -> dict:
    root, output, overlap_path, residual_path = (path.resolve() for path in
                                                  (root, output, overlap_path, residual_path))
    summary_path = root / "summary.json"
    summary = json.loads(summary_path.read_text())
    expected = {(system, bank, train) for system in SYSTEMS
                for bank in BANK_SEEDS for train in TRAIN_SEEDS}
    actual = {(row["system"], int(row["bank_seed"]), int(row["train_seed"]))
              for row in summary["results"]}
    if (summary["status"] != "E04_R_EXPLORATORY_GATE_FAILED_NOT_PAPER_CLAIM" or
            summary["completed"] != 27 or summary["failed"] != 0 or actual != expected or
            summary["test_used_for_selection"] or summary["scientific_performance_result"]):
        raise ValueError("E04-R exploratory summary is incomplete")
    overlap = json.loads(overlap_path.read_text())
    residual = json.loads(residual_path.read_text())
    if (residual["status"] != "PASS_27_EXPLORATORY_E04_R_PHYSICAL_RESIDUALS_NOT_PAPER_CLAIM" or
            residual["rows"] != 27 or not residual["physical_residual_result"] or
            residual["paper_faithful_result"] or residual["test_used_for_selection"]):
        raise ValueError("E04-R residual audit is incomplete")
    residual_by_key = {(row["system"], int(row["bank_seed"]), int(row["train_seed"])): row
                       for row in residual["rows_data"]}
    rows = []
    rank_by_bank = {}
    for system, values in overlap["systems"].items():
        rank_by_bank[system] = {seed: rank for seed, rank in
                                zip(BANK_SEEDS, values["ranks"])}
    for system, bank_seed, train_seed in sorted(expected):
        record = next(item for item in summary["results"]
                      if item["system"] == system and int(item["bank_seed"]) == bank_seed and
                      int(item["train_seed"]) == train_seed)
        metrics_path = Path(record["metrics"])
        metrics = json.loads(metrics_path.read_text())
        checkpoint = metrics_path.with_name("checkpoint.pt")
        expected_rank = rank_by_bank[system][bank_seed]
        if (metrics["experiment_id"] != "E04_R_EXPLORATORY_MSE" or
                metrics["gate_status"] != "E04_R_EXPLORATORY_GATE_FAILED_NOT_PAPER_CLAIM" or
                metrics["system"] != system or metrics["variant"] != "physics_true" or
                int(metrics["seed"]) != train_seed or metrics["test_used_for_selection"] or
                metrics["scientific_performance_result"] or not checkpoint.is_file() or
                int(record["rank"]) != expected_rank or metrics["standardized_test_mse"] < 0):
            raise ValueError(f"invalid E04-R MSE artifact: {metrics_path}")
        rows.append({"system": system, "bank_seed": bank_seed, "train_seed": train_seed,
                     "rank": expected_rank,
                     "mse_std": float(metrics["standardized_test_mse"]),
                     "best_val_loss": float(metrics["best_val_loss"]),
                     "training_wall_sec": float(metrics["training_wall_sec"]),
                     "prediction_residual_mean": residual_by_key[(system, bank_seed, train_seed)]["prediction_residual_mean"],
                     "prediction_residual_sample_sd": residual_by_key[(system, bank_seed, train_seed)]["prediction_residual_sample_sd"],
                     "metrics_sha256": sha(metrics_path),
                     "checkpoint_sha256": sha(checkpoint)})
    by_bank = []
    for system in SYSTEMS:
        for bank_seed in BANK_SEEDS:
            values = [row["mse_std"] for row in rows
                      if row["system"] == system and row["bank_seed"] == bank_seed]
            residual_values = [row["prediction_residual_mean"] for row in rows
                               if row["system"] == system and row["bank_seed"] == bank_seed]
            by_bank.append({"system": system, "bank_seed": bank_seed,
                            "rank": rank_by_bank[system][bank_seed],
                            "mse_mean": statistics.mean(values),
                            "mse_sample_sd": statistics.stdev(values),
                            "prediction_residual_mean": statistics.mean(residual_values),
                            "prediction_residual_sample_sd": statistics.stdev(residual_values),
                            "train_seed_count": len(values)})
    by_system = []
    for system in SYSTEMS:
        values = [row["mse_std"] for row in rows if row["system"] == system]
        residual_values = [row["prediction_residual_mean"] for row in rows if row["system"] == system]
        by_system.append({"system": system, "mse_mean": statistics.mean(values),
                          "mse_sample_sd": statistics.stdev(values),
                          "prediction_residual_mean": statistics.mean(residual_values),
                          "prediction_residual_sample_sd": statistics.stdev(residual_values),
                          "bank_count": len(BANK_SEEDS),
                          "train_seed_count": len(TRAIN_SEEDS)})
    report = {"status": STATUS, "jobs": len(rows), "systems": list(SYSTEMS),
              "bank_seeds": list(BANK_SEEDS), "train_seeds": list(TRAIN_SEEDS),
              "model_level_mse_result": True, "physical_residual_result": True,
              "test_used_for_selection": False, "paper_faithful_result": False,
              "rank_consistency": overlap["rank_consistency"],
              "claim_boundary": "Descriptive exploratory candidate-model MSE and physical residual; model uses bank-specific response projectors without certified rho/pi supervision. No paper-faithful stability or ranking claim.",
              "rows": rows, "by_bank": by_bank, "by_system": by_system,
              "launcher_summary_sha256": sha(summary_path),
              "overlap_sha256": sha(overlap_path),
              "residual_sha256": sha(residual_path)}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--overlap", type=Path, required=True)
    parser.add_argument("--residual", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out, args.overlap, args.residual)
    print(json.dumps({key: report[key] for key in
                      ("status", "jobs", "systems", "bank_seeds", "train_seeds",
                       "model_level_mse_result", "physical_residual_result")}, indent=2))


if __name__ == "__main__":
    main()
