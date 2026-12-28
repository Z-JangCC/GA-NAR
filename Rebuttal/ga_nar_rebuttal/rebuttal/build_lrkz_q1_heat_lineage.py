"""Build per-checkpoint lineage for the Heat FEM Q1 reconciliation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    workspace = root.parents[1]
    source_files = {
        "main_replay": root / "audits/replay_main_heat.csv",
        "h7_replay": root / "audits/replay_h7_heat.csv",
        "comparison": root / "audits/protocol_comparison_heat.csv",
        "reconciliation": root / "audits/reconciliation.md",
        "submitted_pdf": root.parent / "Doc/61524_GA_NAR_Geometry_Adaptive.pdf",
        "main_physics_code": workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/ganar_lw_independent/physics_satisfaction.py",
        "h7_physics_code": workspace / "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE/ganar_lw_independent/physics_satisfaction.py",
        "main_reproduction_script": workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/reproduce_all.sh",
        "h7_reproduction_script": workspace / "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE/reproduce_controlled_ablation.sh",
    }
    for path in source_files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    rows = []
    model_role = {"pm_relu": "Original Baseline", "pm_softplus": "Original Baseline",
                  "ganar_relu": "Full GA-NAR", "ganar_softplus": "Full GA-NAR"}
    for protocol, filename in (("LEGACY_MAIN_RIDGE", "replay_main_heat.csv"),
                               ("LEGACY_H7_ANCHOR", "replay_h7_heat.csv")):
        with (root / "audits" / filename).open(newline="") as stream:
            source = list(csv.DictReader(stream))
        for row in source:
            role = model_role[row["model"]]
            checkpoint = Path(row["checkpoint_path"])
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            rows.append({
                "protocol_id": protocol,
                "table_role": "Table 3" if protocol == "LEGACY_MAIN_RIDGE" else "Tables 9-10",
                "system": row["system"], "activation": row["activation"],
                "model_role": role, "model_name": row["model"], "seed": int(row["seed"]),
                "checkpoint_path": row["checkpoint_path"], "checkpoint_sha256": sha(checkpoint),
                "prediction_sha256": row["prediction_sha256"],
                "residual_sha256": row["residual_sha256"],
                "replayed_mse": float(row["replayed_mse"]),
                "saved_mse": float(row["saved_mse"]),
                "mse_relative_error": float(row["mse_relative_error"]),
                "replayed_residual_norm_mean": float(row["replayed_residual_norm_mean"]),
                "saved_residual_norm_mean": float(row["saved_residual_norm_mean"]),
                "residual_relative_error": float(row["residual_relative_error"]),
                "architecture_truth": row["architecture"],
                "evaluator_protocol": "strict checkpoint load; same saved test split; FP64 residual replay",
            })
    if len(rows) != 24:
        raise ValueError(f"expected 24 Heat checkpoint rows, found {len(rows)}")
    out = {
        "status": "LRKZ_Q1_HEAT_PER_CHECKPOINT_LINEAGE_COMPLETE",
        "rows": rows,
        "source_hashes": {key: sha(path) for key, path in source_files.items()},
        "baseline_checkpoint_sets_identical_across_protocols": None,
        "full_checkpoint_sets_identical_across_protocols": None,
        "claim_boundary": "Lineage proves which checkpoint and evaluator produced each Heat value. It does not infer the missing historical training command or make the two legacy protocols statistically poolable.",
    }
    # The baseline equality assertion is checked explicitly by role and seed.
    for role in ("Original Baseline", "Full GA-NAR"):
        for activation in ("relu", "softplus"):
            main = {f'{r["activation"]}/{r["seed"]}': r["checkpoint_sha256"] for r in rows
                    if r["protocol_id"] == "LEGACY_MAIN_RIDGE" and r["model_role"] == role and r["activation"] == activation}
            h7 = {f'{r["activation"]}/{r["seed"]}': r["checkpoint_sha256"] for r in rows
                  if r["protocol_id"] == "LEGACY_H7_ANCHOR" and r["model_role"] == role and r["activation"] == activation}
            out.setdefault("checkpoint_equivalence", []).append({"role": role, "activation": activation,
                                                                  "identical": main == h7, "main": main, "h7": h7})
    out["baseline_checkpoint_sets_identical_across_protocols"] = all(
        item["identical"] for item in out["checkpoint_equivalence"]
        if item["role"] == "Original Baseline")
    out["full_checkpoint_sets_identical_across_protocols"] = all(
        item["identical"] for item in out["checkpoint_equivalence"]
        if item["role"] == "Full GA-NAR")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"status": out["status"], "rows": len(rows),
                      "source_files": len(source_files)}, indent=2))


if __name__ == "__main__":
    main()
