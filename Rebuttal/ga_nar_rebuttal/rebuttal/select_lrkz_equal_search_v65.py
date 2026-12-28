"""Freeze the 35 per-arm V65 candidates using seed-0 validation only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    model_root = root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_TRAIN_V65"
    launch_path = model_root / "pilot_launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_FIVE_ARM_EQUAL_VALIDATION_SEARCH_V65" or
            config["candidate_selection_seed"] != 0 or
            list(config["candidate_grid"]) != ["A", "B"] or
            launch["status"] != "LRKZ_V65_PILOT_PROCESSES_COMPLETE" or
            launch["expected_jobs"] != 70 or launch["passed_processes"] != 70 or
            launch["failed_processes"] != 0 or
            launch["config_sha256"] != sha(config_path) or
            launch["test_or_holdout_used_for_selection"]):
        raise ValueError("V65 equal-search pilot incomplete")
    if output.exists():
        raise FileExistsError(output)
    selections, rows = {}, []
    for system, activations in config["systems"].items():
        for activation in activations:
            for variant in config["variants"]:
                key = f"{system}/{activation}/{variant}"
                candidates = {}
                for candidate in ("A", "B"):
                    folder = model_root / system / activation / variant / candidate / "0"
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    if (metric["status"] != "LRKZ_V65_EQUAL_SEARCH_VALIDATION_ONLY_CHECKPOINT" or
                            (metric["system"], metric["activation"], metric["variant"],
                             metric["candidate"], metric["seed"]) !=
                            (system, activation, variant, candidate, 0) or
                            metric["epochs_completed"] != 400 or
                            metric["source_hashes"]["config"] != sha(config_path) or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["test_or_holdout_used_for_training_or_selection"] or
                            not math.isfinite(metric["best_val_prediction_mse"])):
                        raise ValueError(f"V65 invalid pilot candidate: {folder}")
                    candidates[candidate] = {
                        "validation_mse": metric["best_val_prediction_mse"],
                        "best_epoch": metric["best_epoch"],
                        "checkpoint_sha256": sha(checkpoint_path),
                        "metrics_sha256": sha(metric_path),
                        "trainable_parameters": metric["trainable_parameters"],
                    }
                if (candidates["A"]["trainable_parameters"] !=
                        candidates["B"]["trainable_parameters"]):
                    raise ValueError(f"V65 candidate capacity differs: {key}")
                selected = min(("A", "B"), key=lambda candidate:
                               (candidates[candidate]["validation_mse"], candidate))
                selections[key] = selected
                rows.append({"system": system, "activation": activation,
                             "variant": variant, "candidates": candidates,
                             "selected": selected})
    if len(rows) != 35 or len(selections) != 35:
        raise ValueError("V65 selection coverage incomplete")
    result = {
        "status": "LRKZ_V65_VALIDATION_ONLY_CANDIDATES_SELECTED",
        "selected_candidates": selections,
        "rows": rows, "arms": 35, "candidates_per_arm": 2,
        "epochs_per_candidate": 400,
        "selection_seed": 0,
        "selection_metric": "minimum supervised validation standardized prediction MSE",
        "test_or_holdout_used_for_selection": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path),
                          "pilot_launch": sha(launch_path),
                          "selection_code": sha(Path(__file__))},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = select(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "arms": result["arms"]}, indent=2))


if __name__ == "__main__":
    main()
