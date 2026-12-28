"""Aggregate active layer-wise Heat replays across three center banks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(root: Path, output: Path, table: Path) -> dict:
    root, output, table = root.resolve(), output.resolve(), table.resolve()
    audits = {
        101: root / "audits/abok_q2_heat_paperfaithful_layerwise_v5_verification.json",
        202: root / "audits/abok_q2_heat_paperfaithful_layerwise_bank202_verification.json",
        303: root / "audits/abok_q2_heat_paperfaithful_layerwise_bank303_verification.json",
    }
    rows, by_bank = [], []
    source_hashes = {}
    for bank, path in audits.items():
        report = json.loads(path.read_text())
        if (report["status"] != "PASS_THREE_ACTIVE_LAYERWISE_HEAT_REPLAYS_EXPLORATORY"
                or report["jobs"] != 3 or not report["all_mse_gains_positive"]
                or report["test_used_for_selection"] or report["paper_faithful_result"]
                or report["geometry_gate_certified"]):
            raise ValueError(f"Invalid active layerwise bank audit: {bank}")
        for row in report["rows"]:
            row = {**row, "bank_seed": bank}
            rows.append(row)
        by_bank.append({
            "bank_seed": bank,
            "mse_mean": statistics.mean(row["mse_std"] for row in report["rows"]),
            "pm_mse_mean": statistics.mean(row["pm_mse_std"] for row in report["rows"]),
            "residual_mean": statistics.mean(row["physical_residual_mean"] for row in report["rows"]),
            "pm_residual_mean": statistics.mean(row["pm_physical_residual_mean"] for row in report["rows"]),
            "mse_gain_mean_pct": statistics.mean(row["mse_gain_pct"] for row in report["rows"]),
            "residual_gain_mean_pct": statistics.mean(row["residual_gain_pct"] for row in report["rows"]),
            "mse_wins": sum(row["mse_gain_pct"] > 0 for row in report["rows"]),
            "residual_wins": sum(row["residual_gain_pct"] > 0 for row in report["rows"]),
        })
        source_hashes[str(path.relative_to(root))] = sha(path)
    if len(rows) != 9 or any(row["mse_gain_pct"] <= 0 for row in rows):
        raise ValueError("Active layerwise bank matrix is incomplete")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    result = {
        "status": "PASS_NINE_ACTIVE_LAYERWISE_HEAT_CENTER_REPLAYS_EXPLORATORY",
        "system": "nonlinear_heat_fem", "banks": 3, "jobs": 9,
        "all_mse_gains_positive": True,
        "all_bank_mean_residual_gains_positive": all(row["residual_gain_mean_pct"] > 0 for row in by_bank),
        "all_residual_gains_positive_per_seed": all(row["residual_gain_pct"] > 0 for row in rows),
        "residual_win_count": sum(row["residual_gain_pct"] > 0 for row in rows),
        "residual_loss_count": sum(row["residual_gain_pct"] <= 0 for row in rows),
        "mse_mean": statistics.mean(row["mse_std"] for row in rows),
        "pm_mse_mean": statistics.mean(row["pm_mse_std"] for row in rows),
        "residual_mean": statistics.mean(row["physical_residual_mean"] for row in rows),
        "pm_residual_mean": statistics.mean(row["pm_physical_residual_mean"] for row in rows),
        "bank_mean_mse_range_pct": 100 * (max(row["mse_mean"] for row in by_bank) - min(row["mse_mean"] for row in by_bank)) / statistics.mean(row["mse_mean"] for row in by_bank),
        "by_bank": by_bank, "rows": rows,
        "test_used_for_selection": False, "paper_faithful_result": False,
        "geometry_gate_certified": False,
        "source_sha256": source_hashes,
        "claim_boundary": "Active Eq. (11) path across three independent Heat center banks. All nine MSEs and all three bank-mean residuals improve, while four of nine individual residuals remain slightly above PM. Appendix J is not certified."
    }
    source_hashes["table"] = sha(table)
    source_hashes["code"] = sha(Path(__file__))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root, args.out, args.table)
    print(json.dumps({key: result[key] for key in
                      ("status", "jobs", "mse_mean", "pm_mse_mean", "residual_mean",
                       "pm_residual_mean", "bank_mean_mse_range_pct", "by_bank")}, indent=2))


if __name__ == "__main__":
    main()
