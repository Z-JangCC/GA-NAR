"""Combine three independently replayed main-launcher-style bank matrices."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


SOURCES = {
    "ieee118_acpf": ("ieee", 1024, "ABOK_Q2_IEEE_MAINSTYLE_TARGETS_V1"),
    "kuramoto64": ("kuramoto", 512, "ABOK_Q2_KURAMOTO_MAINSTYLE_TARGETS_V1"),
    "nonlinear_heat_fem": ("heat", 512, "ABOK_Q2_HEAT_MAINSTYLE_TARGETS_V1"),
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def summarize(root: Path, output: Path, table: Path) -> dict:
    root, output, table = root.resolve(), output.resolve(), table.resolve()
    rows, source_hashes = [], {}
    total_pairs = 0
    for system, (short, center_count, target_root) in SOURCES.items():
        audit_path = root / "audits" / f"abok_q2_{short}_mainstyle_verification.json"
        audit = json.loads(audit_path.read_text())
        expected_status = f"PASS_NINE_{short.upper()}_MAINSTYLE_CHECKPOINT_REPLAYS_EXPLORATORY"
        if (audit["status"] != expected_status or audit["jobs"] != 9 or
                audit["independent_banks"] != 3 or len(audit["rows"]) != 9 or
                len(audit["by_bank"]) != 3 or
                {item["bank_seed"] for item in audit["rows"]} != {101, 202, 303} or
                {item["train_seed"] for item in audit["rows"]} != {0, 1, 2} or
                audit["rho_pi_weights"] != [.5, .5] or
                not audit["supervised_splits_fixed"] or
                audit["test_used_for_selection"] or audit["paper_faithful_result"]):
            raise ValueError(f"Incomplete main-style matrix: {system}")
        for bank in (101, 202, 303):
            manifest_path = root / "rebuttal_runs" / target_root / system / str(bank) / "manifest.json"
            manifest = json.loads(manifest_path.read_text())
            if (manifest["centers"] != center_count or
                    manifest["response_directions_per_center"] != 8 or
                    manifest["allocation_directions_per_center"] != 8 or
                    manifest["hutchinson_probes_per_center"] != 8 or
                    manifest["response_scales"] != [0.02, 0.01, 0.005, 0.0025] or
                    not manifest["train_only"] or manifest["test_used"] or
                    manifest["geometry_gate_certified"]):
                raise ValueError(f"Construction budget differs: {system}/{bank}")
            source_hashes[str(manifest_path.relative_to(root))] = sha(manifest_path)
        source_hashes[str(audit_path.relative_to(root))] = sha(audit_path)
        members = audit["rows"]
        trained_heads = sum(item["rho_head_weight_norm"] > 0 and
                            item["pi_head_weight_norm"] > 0 for item in members)
        epoch_minus_one = sum(item["best_epoch"] == -1 for item in members)
        rows.append({
            "system": system, "centers_per_bank": center_count,
            "bank_count": 3, "train_seeds_per_bank": 3,
            "selected_ranks": ";".join(str(item["rank"]) for item in audit["by_bank"]),
            "bank_mean_mse_min": min(item["mse_mean"] for item in audit["by_bank"]),
            "bank_mean_mse_max": max(item["mse_mean"] for item in audit["by_bank"]),
            "mse_bank_mean_range_pct": audit["mse_bank_mean_range_pct"],
            "residual_bank_mean_range_pct": audit["residual_bank_mean_range_pct"],
            "paired_mse_gain_mean_pct": statistics.mean(item["mse_gain_pct"] for item in members),
            "paired_residual_gain_mean_pct": statistics.mean(item["residual_gain_pct"] for item in members),
            "mse_win_count": sum(item["mse_gain_pct"] > 0 for item in members),
            "residual_win_count": sum(item["residual_gain_pct"] > 0 for item in members),
            "epoch_minus_one_count": epoch_minus_one,
            "trained_rho_pi_head_count": trained_heads,
            "paper_faithful_result": False,
        })
        total_pairs += len(members)
    if total_pairs != 27:
        raise ValueError("Main-style bank matrix is incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    source_hashes["table"] = sha(table)
    source_hashes["code"] = sha(Path(__file__))
    result = {
        "status": "PASS_27_MAINSTYLE_LEGACY_REPLAYS_EXPLORATORY",
        "systems": len(rows), "independent_banks": 9, "model_runs": total_pairs,
        "all_mse_gains_positive": all(row["mse_win_count"] == 9 for row in rows),
        "all_residual_gains_positive": all(row["residual_win_count"] == 9 for row in rows),
        "rows": rows, "test_used_for_selection": False,
        "paper_faithful_result": False, "source_sha256": source_hashes,
        "claim_boundary": "Main-launcher auxiliary weights with bank-specific physical rho/pi targets give end-to-end legacy anchor-only gains for all tested pairs. Many selected IEEE/Kuramoto checkpoints are epoch -1 with untrained rho/pi heads; none verifies the manuscript layer-wise mechanism or Appendix J gate. IEEE geometry targets use compatible 180-output response while its model predicts the original 181 outputs."
    }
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
    print(json.dumps({"status": result["status"], "model_runs": result["model_runs"],
                      "rows": result["rows"]}, indent=2))


if __name__ == "__main__":
    main()
