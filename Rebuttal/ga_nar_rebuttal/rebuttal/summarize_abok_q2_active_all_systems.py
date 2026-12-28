"""Combine independently replayed active Q2 results by system and center bank."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    cross_path = root / "audits/abok_q2_cross_system_active_verification.json"
    heat_path = root / "audits/abok_q2_heat_active_layerwise_cross_bank.json"
    cross = json.loads(cross_path.read_text())
    heat = json.loads(heat_path.read_text())
    if (cross["status"] != "PASS_18_ORIGINAL_BUDGET_ACTIVE_CHECKPOINT_REPLAYS_EXPLORATORY" or
            len(cross["rows"]) != 18 or heat["jobs"] != 9 or
            cross["test_used_for_selection"] or heat["test_used_for_selection"]):
        raise ValueError("Active three-system Q2 sources incomplete")
    rows = [{"system": row["system"], "bank_seed": row["bank_seed"],
             "train_seed": row["train_seed"], "mse_std": row["mse_std"],
             "pm_mse_std": row["pm_mse_std"],
             "physical_residual_mean": row["physical_residual_mean"],
             "pm_physical_residual_mean": row["pm_physical_residual_mean"]}
            for row in cross["rows"]]
    rows.extend({"system": "nonlinear_heat_fem", "bank_seed": row["bank_seed"],
                 "train_seed": row["seed"], "mse_std": row["mse_std"],
                 "pm_mse_std": row["pm_mse_std"],
                 "physical_residual_mean": row["physical_residual_mean"],
                 "pm_physical_residual_mean": row["pm_physical_residual_mean"]}
                for row in heat["rows"])
    systems = []
    for system in ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"):
        subset = [row for row in rows if row["system"] == system]
        if len(subset) != 9 or {(row["bank_seed"], row["train_seed"]) for row in subset} != {
                (bank, seed) for bank in (101, 202, 303) for seed in (0, 1, 2)}:
            raise ValueError(f"Incomplete active bank/seed matrix: {system}")
        by_bank = []
        for bank in (101, 202, 303):
            bank_rows = [row for row in subset if row["bank_seed"] == bank]
            by_bank.append({"bank_seed": bank,
                            "mse_mean": statistics.mean(row["mse_std"] for row in bank_rows),
                            "pm_mse_mean": statistics.mean(row["pm_mse_std"] for row in bank_rows),
                            "residual_mean": statistics.mean(row["physical_residual_mean"] for row in bank_rows),
                            "pm_residual_mean": statistics.mean(row["pm_physical_residual_mean"] for row in bank_rows),
                            "mse_wins": sum(row["mse_std"] < row["pm_mse_std"] for row in bank_rows),
                            "residual_wins": sum(row["physical_residual_mean"] < row["pm_physical_residual_mean"] for row in bank_rows)})
        mse = statistics.mean(row["mse_std"] for row in subset)
        pm_mse = statistics.mean(row["pm_mse_std"] for row in subset)
        residual = statistics.mean(row["physical_residual_mean"] for row in subset)
        pm_residual = statistics.mean(row["pm_physical_residual_mean"] for row in subset)
        systems.append({"system": system, "runs": 9, "independent_center_banks": 3,
                        "mse_mean": mse, "pm_mse_mean": pm_mse,
                        "mse_gain_pct": 100 * (1 - mse / pm_mse),
                        "mse_wins": sum(row["mse_std"] < row["pm_mse_std"] for row in subset),
                        "mse_bank_mean_wins": sum(bank["mse_mean"] < bank["pm_mse_mean"] for bank in by_bank),
                        "mse_bank_mean_range_pct": 100 * (max(bank["mse_mean"] for bank in by_bank) -
                                                         min(bank["mse_mean"] for bank in by_bank)) / mse,
                        "residual_mean": residual, "pm_residual_mean": pm_residual,
                        "residual_gain_pct": 100 * (1 - residual / pm_residual),
                        "residual_wins": sum(row["physical_residual_mean"] <
                                             row["pm_physical_residual_mean"] for row in subset),
                        "residual_bank_mean_wins": sum(bank["residual_mean"] <
                                                       bank["pm_residual_mean"] for bank in by_bank),
                        "by_bank": by_bank})
    report = {"status": "ABOK_Q2_ACTIVE_THREE_SYSTEM_ORIGINAL_BUDGET_SUMMARY",
              "systems": systems, "rows": rows,
              "all_systems_mean_mse_gain": all(item["mse_gain_pct"] > 0 for item in systems),
              "all_center_banks_mean_mse_gain": all(item["mse_bank_mean_wins"] == 3 for item in systems),
              "all_center_banks_mean_dual_metric_gain": all(
                  item["mse_bank_mean_wins"] == 3 and item["residual_bank_mean_wins"] == 3
                  for item in systems),
              "all_27_seed_mse_gains": all(item["mse_wins"] == 9 for item in systems),
              "test_used_for_selection": False,
              "original_appendix_j_certified": False,
              "source_sha256": {"cross_active": sha(cross_path),
                                "heat_active": sha(heat_path), "code": sha(Path(__file__))},
              "claim_boundary": "The center bank is the outer resampling unit. This exploratory active model comparison uses the original 8-direction/8-probe construction budget and does not certify the submitted Appendix J gate."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.root, args.out)
    print(json.dumps({"status": report["status"],
                      "systems": report["systems"],
                      "all_systems_mean_mse_gain": report["all_systems_mean_mse_gain"],
                      "all_27_seed_mse_gains": report["all_27_seed_mse_gains"]}, indent=2))


if __name__ == "__main__":
    main()
