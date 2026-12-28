"""Audit all seven H7 settings for actual trainable and total parameter parity."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


VARIANTS = {"Original Baseline": "pm", "Capacity Control": "capacity",
            "Generic Geometry Control": "generic_geometry", "Full GA-NAR": "ganar"}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(release: Path, h7_verification: Path, output: Path) -> dict:
    release, h7_verification, output = (release.resolve(), h7_verification.resolve(),
                                        output.resolve())
    replay = json.loads(h7_verification.read_text())
    if replay["status"] != "PASS" or replay["runs"] != 84:
        raise ValueError("full H7 checkpoint replay is required")
    results = release / "ganar_lw_independent/results"
    seed_csv = results / "final_ga_ablation_per_seed.csv"
    with seed_csv.open(newline="") as stream:
        seed_rows = list(csv.DictReader(stream))
    if len(seed_rows) != 84:
        raise ValueError("H7 seven-setting seed CSV is incomplete")
    settings = sorted({(row["system"], row["activation"]) for row in seed_rows})
    if len(settings) != 7:
        raise ValueError("H7 setting count changed")
    source_hashes = {name: sha(release / "ganar_lw_independent" / name) for name in (
        "run_one.py", "models/ablation.py", "models/layerwise_ganar.py",
        "training/trainer.py", "protocol/final_protocol.yaml")}
    detailed = []
    cells = []
    for system, activation in settings:
        by_variant = {}
        for label, prefix in VARIANTS.items():
            model = f"{prefix}_{activation}"
            selected = [row for row in seed_rows if (row["system"], row["activation"],
                                                    row["method"]) == (system, activation, label)]
            if sorted(int(row["seed"]) for row in selected) != [0, 1, 2]:
                raise ValueError(f"incomplete H7 seeds: {system}/{activation}/{label}")
            entries = []
            for row in selected:
                seed = int(row["seed"])
                run = results / system / model / str(seed)
                metrics_path, checkpoint = run / "metrics.json", run / "checkpoint.pt"
                metrics = json.loads(metrics_path.read_text())
                if (metrics["model"] != model or metrics["seed"] != seed or
                        metrics["system"] != system or metrics["status"] != "completed" or
                        metrics["protocol"] != "ganar-lw-independent-v1" or
                        not 0 < metrics["parameter_count"] <= metrics["total_parameter_count"] or
                        not 0 < metrics["epochs_completed"] <= 400 or
                        abs(metrics["mse_std"] - float(row["mse_std"])) > 1e-12):
                    raise ValueError(f"H7 capacity source does not match per-seed CSV: {run}")
                record = {"system": system, "activation": activation, "variant": label,
                          "seed": seed, "model": model,
                          "trainable_parameters": int(metrics["parameter_count"]),
                          "total_parameters": int(metrics["total_parameter_count"]),
                          "epochs_completed": int(metrics["epochs_completed"]),
                          "training_wall_sec": float(metrics["wall_time"]),
                          "protocol_hash": metrics["protocol_hash"],
                          "dataset_sha256": metrics["data_manifest"]["dataset_sha256"],
                          "metrics_sha256": sha(metrics_path),
                          "checkpoint_sha256": sha(checkpoint),
                          "replay_status": "FULL_H7_CHECKPOINT_REPLAYED"}
                detailed.append(record)
                entries.append(record)
            if len({record["trainable_parameters"] for record in entries}) != 1 or \
               len({record["total_parameters"] for record in entries}) != 1:
                raise ValueError(f"parameter count varies across seeds: {system}/{model}")
            by_variant[label] = entries[0]
        full = by_variant["Full GA-NAR"]["trainable_parameters"]
        cap = by_variant["Capacity Control"]["trainable_parameters"]
        generic = by_variant["Generic Geometry Control"]["trainable_parameters"]
        cells.append({"system": system, "activation": activation,
                      "baseline_trainable": by_variant["Original Baseline"]["trainable_parameters"],
                      "capacity_trainable": cap, "generic_trainable": generic,
                      "full_labeled_legacy_trainable": full,
                      "capacity_gap_relative_to_full": (cap - full) / full,
                      "generic_gap_relative_to_full": (generic - full) / full,
                      "capacity_strictly_parameter_matched": cap == full,
                      "generic_strictly_parameter_matched": generic == full,
                      "source_protocol_hash": by_variant["Full GA-NAR"]["protocol_hash"],
                      "seed_count_per_variant": 3})
    if len(detailed) != 84 or len(cells) != 7:
        raise ValueError("H7 capacity audit is incomplete")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cells[0]))
        writer.writeheader(); writer.writerows(cells)
    report = {"status": "H7_SEVEN_SETTINGS_NOT_STRICTLY_PARAMETER_MATCHED",
              "settings": len(cells), "seed_checkpoint_rows": len(detailed),
              "capacity_matched_cells": sum(row["capacity_strictly_parameter_matched"] for row in cells),
              "generic_matched_cells": sum(row["generic_strictly_parameter_matched"] for row in cells),
              "capacity_gap_range": [min(row["capacity_gap_relative_to_full"] for row in cells),
                                     max(row["capacity_gap_relative_to_full"] for row in cells)],
              "generic_gap_range": [min(row["generic_gap_relative_to_full"] for row in cells),
                                    max(row["generic_gap_relative_to_full"] for row in cells)],
              "correction_target_rule": "run_one.py sizes GenericAblation correction against reference.delta_output + reference.input_skip, not all Full-labeled trainable modules",
              "model_path_status": "LEGACY_ANCHOR_ONLY_NOT_LAYERWISE_MECHANISM",
              "source_seed_csv_sha256": sha(seed_csv),
              "h7_replay_verification_sha256": sha(h7_verification),
              "source_code_sha256": source_hashes,
              "cells_csv_sha256": sha(output.with_suffix(".csv")),
              "cells": cells, "source_runs": detailed,
              "claim_boundary": "H7 controls match a selected correction-component target but do not match the Full-labeled trainable/total model capacity; their 7-setting results cannot isolate the submitted layer-wise mechanism."}
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--h7-verification", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.release, args.h7_verification, args.out)
    print(json.dumps({key: report[key] for key in (
        "status", "settings", "seed_checkpoint_rows", "capacity_matched_cells",
        "generic_matched_cells", "capacity_gap_range", "generic_gap_range")},
                     indent=2))


if __name__ == "__main__":
    main()
