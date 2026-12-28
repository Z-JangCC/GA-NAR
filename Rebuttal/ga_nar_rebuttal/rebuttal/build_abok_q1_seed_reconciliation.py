"""Join historical Heat checkpoints, launcher settings, and strict per-seed replay."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def build(root: Path, output: Path, table: Path) -> dict:
    root, output, table = root.resolve(), output.resolve(), table.resolve()
    sources = {"table3": root / "audits/replay_main_heat.csv",
               "table9_10": root / "audits/replay_h7_heat.csv"}
    checkpoint_path = root / "audits/abok_q1_checkpoint_configuration.json"
    launcher_path = root / "audits/abok_q1_protocol_diagnostic.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    launcher = json.loads(launcher_path.read_text())
    if (checkpoint["status"] != "PASS_HEAT_CHECKPOINT_SELECTION_TERMS" or
            not launcher["released_script_loss_weights_differ"] or
            launcher["historical_command_proven"]):
        raise ValueError("Q1 configuration source changed")
    selections = {(row["protocol"], row["activation"], row["seed"]): row
                  for row in checkpoint["rows"]}
    records = []
    for protocol, path in sources.items():
        for row in read_csv(path):
            if row["model"].startswith("pm_"):
                continue
            activation = row["activation"]
            seed = int(row["seed"])
            selected = selections[("table3" if protocol == "table3" else "table9",
                                   activation, seed)]
            checkpoint_file = Path(row["checkpoint_path"])
            if (selected["checkpoint_sha256"] != sha(checkpoint_file) or
                    abs(float(row["replayed_mse"]) - float(row["saved_mse"])) > 1e-12):
                raise ValueError(f"Q1 replay/checkpoint mismatch: {protocol}/{activation}/{seed}")
            records.append({"paper_tables": "Table 3" if protocol == "table3" else "Tables 9/10",
                            "paper_role": "Section 5.4 main results" if protocol == "table3" else
                                          "Appendix H independent controlled experiment",
                            "activation": activation, "seed": seed,
                            "launcher_rho_pi": "0.5/0.5" if protocol == "table3" else "0/0",
                            "selected_epoch": selected["best_epoch"],
                            "inferred_val_physics_weight": selected["inferred_validation_residual_weight"],
                            "mse_std": float(row["replayed_mse"]),
                            "physical_residual_mean": float(row["replayed_residual_norm_mean"]),
                            "checkpoint_sha256": selected["checkpoint_sha256"],
                            "checkpoint_path": str(checkpoint_file),
                            "prediction_sha256": row["prediction_sha256"]})
    records.sort(key=lambda r: (r["paper_tables"], r["activation"], r["seed"]))
    if len(records) != 12 or len({(r["paper_tables"], r["activation"], r["seed"])
                                  for r in records}) != 12:
        raise ValueError("Q1 twelve Full seed rows incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = {"status": "PASS_Q1_12_HEAT_FULL_SEED_CHECKPOINT_RECONCILIATION",
              "rows": records,
              "section_5_4_source": "Table 3 / LEGACY_MAIN_RIDGE",
              "independent_control_source": "Tables 9 and 10 / LEGACY_H7_ANCHOR",
              "table_9_metric": "standardized test MSE",
              "table_10_metric": "independently recomputed physical-equation residual mean",
              "historical_invocation_unique_cause_proven": False,
              "source_sha256": {**{key: sha(path) for key, path in sources.items()},
                                "checkpoint_audit": sha(checkpoint_path),
                                "launcher_audit": sha(launcher_path),
                                "table": sha(table), "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root, args.out, args.table)
    print(json.dumps({"status": result["status"], "rows": len(result["rows"])}))


if __name__ == "__main__":
    main()
