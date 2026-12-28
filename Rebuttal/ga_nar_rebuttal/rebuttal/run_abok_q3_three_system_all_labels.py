"""Independent Q3 replay with every original-budget extra label in training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np


PROTOCOL = "ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(root: Path, config_path: Path, device: str) -> dict:
    root, config_path = root.resolve(), config_path.resolve()
    workspace = root.parent.parent
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    lock = json.loads(config_path.read_text())
    if (lock["protocol_id"] != PROTOCOL or
            set(lock["systems"]) != {"ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"} or
            lock["train_seeds"] != [0, 1, 2] or
            lock["variant"] != "capacity_warm_nplus" or
            lock["geometry_variant"] != "legacy_n" or
            lock["geometry_epoch_cap"] != 200 or
            not lock["include_in_rebuttal"] or lock["test_used_for_selection"]):
        raise ValueError("Three-system all-label lock differs")
    ledger_path = root / "audits/abok_q3_complete_ledger.json"
    ledger = json.loads(ledger_path.read_text())
    by_system = {row["system"]: row for row in ledger["rows"]}
    output = root / "rebuttal_runs" / PROTOCOL
    output.mkdir(parents=True, exist_ok=True)
    records, summaries = [], []
    for system, spec in lock["systems"].items():
        label_path = root / spec["extra_labels"]
        quality_path = root / spec["quality_audit"]
        dataset_path = release / "data_store/processed" / system / "dataset.npz"
        if not all(path.exists() for path in (label_path, quality_path, dataset_path)):
            raise FileNotFoundError(f"Q3 source is missing: {system}")
        with np.load(dataset_path, allow_pickle=False) as dataset, np.load(
                label_path, allow_pickle=False) as extra:
            base_count = len(dataset["train"])
            extra_count = len(extra["q"])
            if (base_count != spec["base_count"] or extra_count != spec["extra_count"] or
                    len(extra["z"]) != extra_count or
                    extra["q"].shape[1:] != dataset["q"].shape[1:] or
                    extra["z"].shape[1:] != dataset["z"].shape[1:]):
                raise ValueError(f"All-label data dimensions differ: {system}")
        prior = by_system[system]
        if (prior["base_training_labels"] != base_count or
                prior["extra_label_count"] != extra_count or
                spec["epoch_cap"] != (1 if system == "kuramoto64" else 200)):
            raise ValueError(f"Original-budget source differs: {system}")
        label_hash, quality_hash, dataset_hash = (sha(path) for path in
                                                 (label_path, quality_path, dataset_path))
        system_rows = []
        for seed in lock["train_seeds"]:
            run_dir = output / system / lock["variant"] / str(seed)
            metrics_path = run_dir / "metrics.json"
            if not metrics_path.exists():
                command = [sys.executable, "-m", "rebuttal.run_e05_equal_budget_exploratory",
                           "--workspace", str(workspace), "--out", str(output),
                           "--system", system, "--variant", lock["variant"],
                           "--seed", str(seed), "--epochs", str(spec["epoch_cap"]),
                           "--device", device, "--extra-labels", str(label_path),
                           "--label-quality-audit", str(quality_path),
                           "--protocol-id", PROTOCOL, "--require-full-pool"]
                env = os.environ.copy()
                env["PYTHONPATH"] = os.pathsep.join((str(release), str(workspace), str(root)))
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                    env[name] = "1"
                completed = subprocess.run(command, cwd=workspace, env=env,
                                           capture_output=True, text=True)
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "launcher.log").write_text(
                    completed.stdout + "\n" + completed.stderr)
                if completed.returncode or not metrics_path.exists():
                    raise RuntimeError(f"All-label training failed: {system}/{seed}; "
                                       f"see {run_dir / 'launcher.log'}")
            metrics = json.loads(metrics_path.read_text())
            checkpoint = run_dir / "checkpoint.pt"
            predictions = run_dir / "predictions_test.npz"
            full_count = base_count + extra_count
            expected_steps = math.ceil(full_count / 256) * metrics["epochs_completed"]
            if (metrics["protocol"] != PROTOCOL or
                    metrics["system"] != system or metrics["seed"] != seed or
                    metrics["variant"] != lock["variant"] or
                    not metrics["require_full_pool"] or
                    metrics["train_count"] != full_count or
                    metrics["extra_label_count"] != extra_count or
                    metrics["epochs_completed"] < 1 or
                    metrics["epochs_completed"] > spec["epoch_cap"] or
                    metrics["supervised_examples_seen"] !=
                    full_count * metrics["epochs_completed"] or
                    metrics["optimizer_steps"] != expected_steps or
                    metrics["dataset_sha256"] != dataset_hash or
                    metrics["extra_labels_sha256"] != label_hash or
                    metrics["label_quality_audit_sha256"] != quality_hash or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["vectors_sha256"] != sha(predictions) or
                    metrics["test_used_for_selection"]):
                raise ValueError(f"All-label training audit failed: {system}/{seed}")
            geometry_dir = output / system / lock["geometry_variant"] / str(seed)
            geometry_metrics_path = geometry_dir / "metrics.json"
            if not geometry_metrics_path.exists():
                command = [sys.executable, "-m", "rebuttal.run_e05_equal_budget_exploratory",
                           "--workspace", str(workspace), "--out", str(output),
                           "--system", system, "--variant", lock["geometry_variant"],
                           "--seed", str(seed), "--epochs", str(lock["geometry_epoch_cap"]),
                           "--device", device, "--extra-labels", str(label_path),
                           "--label-quality-audit", str(quality_path),
                           "--protocol-id", PROTOCOL]
                env = os.environ.copy()
                env["PYTHONPATH"] = os.pathsep.join((str(release), str(workspace), str(root)))
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                    env[name] = "1"
                completed = subprocess.run(command, cwd=workspace, env=env,
                                           capture_output=True, text=True)
                geometry_dir.mkdir(parents=True, exist_ok=True)
                (geometry_dir / "launcher.log").write_text(
                    completed.stdout + "\n" + completed.stderr)
                if completed.returncode or not geometry_metrics_path.exists():
                    raise RuntimeError(f"Paired geometry training failed: {system}/{seed}; "
                                       f"see {geometry_dir / 'launcher.log'}")
            geo = json.loads(geometry_metrics_path.read_text())
            if (geo["protocol"] != PROTOCOL or geo["variant"] != "legacy_n" or
                    geo["seed"] != seed or geo["train_count"] != base_count or
                    geo["extra_label_count"] != 0 or
                    geo["supervised_examples_seen"] !=
                    base_count * geo["epochs_completed"] or
                    geo["optimizer_steps"] !=
                    math.ceil(base_count / 256) * geo["epochs_completed"] or
                    geo["dataset_sha256"] != dataset_hash or
                    geo["extra_labels_sha256"] != label_hash or
                    geo["checkpoint_sha256"] != sha(geometry_dir / "checkpoint.pt") or
                    geo["vectors_sha256"] != sha(geometry_dir / "predictions_test.npz") or
                    geo["test_used_for_selection"]):
                raise ValueError(f"Paired geometry audit failed: {system}/{seed}")
            row = {"system": system, "seed": seed,
                   "base_count": base_count, "extra_count": extra_count,
                   "trained_unique_count": full_count,
                   "epochs_completed": metrics["epochs_completed"],
                   "supervised_examples_seen": metrics["supervised_examples_seen"],
                   "optimizer_steps": metrics["optimizer_steps"],
                   "best_epoch": metrics["best_epoch"],
                   "mse": metrics["standardized_test_mse"],
                   "residual": metrics["physical_residual_mean"],
                   "training_sec": metrics["training_wall_sec"],
                   "geometry_mse": geo["standardized_test_mse"],
                   "geometry_residual": geo["physical_residual_mean"],
                   "geometry_training_sec": geo["training_wall_sec"],
                   "geometry_epochs_completed": geo["epochs_completed"],
                   "geometry_optimizer_steps": geo["optimizer_steps"],
                   "geometry_checkpoint_sha256": geo["checkpoint_sha256"],
                   "checkpoint_sha256": metrics["checkpoint_sha256"],
                   "label_sha256": label_hash}
            records.append(row)
            system_rows.append(row)
            print(json.dumps({"system": system, "seed": seed,
                              "mse": row["mse"], "residual": row["residual"],
                              "full_pool_epochs": row["epochs_completed"]}), flush=True)
        summaries.append({"system": system,
                          "geometry_construction_sec": prior["geometry_construction_sec"],
                          "label_generation_sec": prior["extra_label_generation_sec"],
                          "base_count": base_count, "extra_count": extra_count,
                          "trained_unique_count": full_count,
                          "geometry_mse": statistics.mean(
                              row["geometry_mse"] for row in system_rows),
                          "geometry_mse_sd": statistics.stdev(
                              row["geometry_mse"] for row in system_rows),
                          "geometry_residual": statistics.mean(
                              row["geometry_residual"] for row in system_rows),
                          "geometry_residual_sd": statistics.stdev(
                              row["geometry_residual"] for row in system_rows),
                          "geometry_training_sec_mean": statistics.mean(
                              row["geometry_training_sec"] for row in system_rows),
                          "geometry_stage_sec": prior["geometry_construction_sec"] +
                              statistics.mean(row["geometry_training_sec"]
                                              for row in system_rows),
                          "historical_geometry_stage_sec": prior["geometry_stage_sec"],
                          "label_mse_mean": statistics.mean(row["mse"] for row in system_rows),
                          "label_mse_sd": statistics.stdev(row["mse"] for row in system_rows),
                          "label_residual_mean": statistics.mean(row["residual"] for row in system_rows),
                          "label_residual_sd": statistics.stdev(row["residual"] for row in system_rows),
                          "label_training_sec_mean": statistics.mean(
                              row["training_sec"] for row in system_rows),
                          "label_stage_sec": prior["extra_label_generation_sec"] +
                              statistics.mean(row["training_sec"] for row in system_rows),
                          "epochs_completed": [row["epochs_completed"] for row in system_rows],
                          "optimizer_steps": [row["optimizer_steps"] for row in system_rows]})
    if len(records) != 9 or len(summaries) != 3:
        raise ValueError("Three-system all-label matrix incomplete")
    table = root / "outputs/result_tables/abok_q3_three_system_all_labels_v2.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = root / "outputs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2.md"
    lines = ["# ABok Q3: All Extra Labels Trained, Three Original Systems", "",
             "These paired results are included in the ABok reviewer response.",
             "Physical generation budgets use the previously measured same-host",
             "geometry and extra-label clocks. Each label epoch permutes and",
             "trains on the complete base+extra pool. The label arm shares",
             "the original seed-matched frozen PM checkpoint with the legacy",
             "geometry correction; model capacity and validation selection",
             "follow the original matched-capacity control. Both training",
             "arms were rerun sequentially on the same device. Stage includes",
             "incremental training but excludes the common PM pretraining.",
             "Kuramoto uses one complete pass because 3.65 million extra",
             "labels already exceed the geometry arm's total supervised",
             "exposures under its original 200-epoch cap.", "",
             "| System | Geometry build s | Label generation s | Base+extra trained | Label full-pool epochs by seed | Stage G/L s | MSE G/L | Residual G/L |",
             "|---|---:|---:|---:|---|---:|---:|---:|"]
    for row in summaries:
        lines.append("| " + " | ".join((row["system"],
            f"{row['geometry_construction_sec']:.2f}",
            f"{row['label_generation_sec']:.2f}",
            f"{row['base_count']}+{row['extra_count']}",
            "/".join(map(str, row["epochs_completed"])),
            f"{row['geometry_stage_sec']:.2f}/{row['label_stage_sec']:.2f}",
            f"{row['geometry_mse']:.6g}/{row['label_mse_mean']:.6g}",
            f"{row['geometry_residual']:.6g}/{row['label_residual_mean']:.6g}")) + " |")
    lines.extend(["", "All nine label checkpoints and exact sample-exposure",
                  "counts are retained in the CSV and protocol directory.", ""])
    report.write_text("\n".join(lines))
    summary = {"status": "PASS_ALL_EXTRA_LABELS_TRAINED_THREE_SYSTEMS_NINE_SEEDS",
               "protocol_id": PROTOCOL, "records": records,
               "systems": summaries, "include_in_rebuttal": lock["include_in_rebuttal"],
               "test_used_for_selection": False,
               "source_sha256": {"config": sha(config_path),
                                 "ledger": sha(ledger_path),
                                 "training_code": sha(root / "rebuttal/run_e05_equal_budget_exploratory.py"),
                                 "runner_code": sha(Path(__file__)),
                                 "table": sha(table), "report": sha(report)}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = run(args.root, args.config, args.device)
    print(json.dumps({"status": result["status"], "runs": len(result["records"])}))


if __name__ == "__main__":
    main()
