"""All-label warm-PM fine-tuning sensitivity for ABok Q3."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

from rebuttal.audit_abok_polish_plan import sha


PROTOCOL = "ABOK_Q3_LABEL_FT_V1"


def run(root: Path, config_path: Path, device: str) -> dict:
    root, config_path = root.resolve(), config_path.resolve()
    workspace = root.parent.parent
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    lock = json.loads(config_path.read_text())
    source_config = json.loads((root / "configs/abok_q3_three_system_all_labels_v2.json").read_text())
    source = json.loads((root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/summary.json").read_text())
    if (lock["protocol_id"] != PROTOCOL or
            lock["source_protocol"] != source["protocol_id"] or
            lock["variant"] != "baseline_warm_nplus" or
            lock["systems"] != list(source_config["systems"]) or
            lock["train_seeds"] != [0, 1, 2] or
            lock["epoch_caps"] != {system: spec["epoch_cap"] for system, spec
                                   in source_config["systems"].items()} or
            lock["test_used_for_selection"]):
        raise ValueError("L-FT protocol or original-budget source differs")
    source_by_system = {item["system"]: item for item in source["systems"]}
    output = root / "rebuttal_runs" / PROTOCOL
    output.mkdir(parents=True, exist_ok=True)
    records, summaries = [], []
    for system in lock["systems"]:
        spec = source_config["systems"][system]
        labels = root / spec["extra_labels"]
        quality = root / spec["quality_audit"]
        dataset = release / "data_store/processed" / system / "dataset.npz"
        label_hash, quality_hash, data_hash = sha(labels), sha(quality), sha(dataset)
        item = source_by_system[system]
        group = []
        for seed in lock["train_seeds"]:
            run_dir = output / system / lock["variant"] / str(seed)
            metrics_path = run_dir / "metrics.json"
            if not metrics_path.exists():
                command = [sys.executable, "-m", "rebuttal.run_e05_equal_budget_exploratory",
                           "--workspace", str(workspace), "--out", str(output),
                           "--system", system, "--variant", lock["variant"],
                           "--seed", str(seed), "--epochs", str(lock["epoch_caps"][system]),
                           "--device", device, "--extra-labels", str(labels),
                           "--label-quality-audit", str(quality),
                           "--protocol-id", PROTOCOL, "--require-full-pool"]
                env = os.environ.copy()
                env["PYTHONPATH"] = os.pathsep.join((str(release), str(workspace), str(root)))
                env["PYTHONDONTWRITEBYTECODE"] = "1"
                for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                    env[name] = "1"
                completed = subprocess.run(command, cwd=workspace, env=env,
                                           capture_output=True, text=True)
                run_dir.mkdir(parents=True, exist_ok=True)
                (run_dir / "launcher.log").write_text(completed.stdout + "\n" +
                                                      completed.stderr)
                if completed.returncode or not metrics_path.exists():
                    raise RuntimeError(f"L-FT failed: {system}/{seed}; see "
                                       f"{run_dir / 'launcher.log'}")
            metric = json.loads(metrics_path.read_text())
            if (metric["protocol"] != PROTOCOL or metric["variant"] != lock["variant"] or
                    metric["seed"] != seed or metric["system"] != system or
                    not metric["require_full_pool"] or
                    metric["train_count"] != item["trained_unique_count"] or
                    metric["extra_label_count"] != spec["extra_count"] or
                    metric["supervised_examples_seen"] !=
                    metric["train_count"] * metric["epochs_completed"] or
                    metric["optimizer_steps"] !=
                    math.ceil(metric["train_count"] / 256) * metric["epochs_completed"] or
                    metric["dataset_sha256"] != data_hash or
                    metric["extra_labels_sha256"] != label_hash or
                    metric["label_quality_audit_sha256"] != quality_hash or
                    metric["checkpoint_sha256"] != sha(run_dir / "checkpoint.pt") or
                    metric["vectors_sha256"] != sha(run_dir / "predictions_test.npz") or
                    metric["test_used_for_selection"]):
                raise ValueError(f"L-FT full-pool audit differs: {system}/{seed}")
            row = {"system": system, "seed": seed,
                   "train_count": metric["train_count"],
                   "epochs_completed": metric["epochs_completed"],
                   "supervised_examples_seen": metric["supervised_examples_seen"],
                   "optimizer_steps": metric["optimizer_steps"],
                   "trainable_parameters": metric["trainable_parameters"],
                   "mse": metric["standardized_test_mse"],
                   "residual": metric["physical_residual_mean"],
                   "training_sec": metric["training_wall_sec"],
                   "checkpoint_sha256": metric["checkpoint_sha256"]}
            group.append(row)
            records.append(row)
            print(json.dumps({"system": system, "seed": seed,
                              "mse": row["mse"], "residual": row["residual"]}), flush=True)
        summaries.append({"system": system, "seeds": len(group),
                          "extra_label_count": spec["extra_count"],
                          "generation_sec": item["label_generation_sec"],
                          "geometry_mse": item["geometry_mse"],
                          "geometry_residual": item["geometry_residual"],
                          "geometry_stage_sec": item["geometry_stage_sec"],
                          "frozen_label_mse": item["label_mse_mean"],
                          "frozen_label_residual": item["label_residual_mean"],
                          "ft_mse_mean": statistics.mean(row["mse"] for row in group),
                          "ft_mse_sample_sd": statistics.stdev(row["mse"] for row in group),
                          "ft_residual_mean": statistics.mean(row["residual"] for row in group),
                          "ft_residual_sample_sd": statistics.stdev(
                              row["residual"] for row in group),
                          "ft_training_sec_mean": statistics.mean(
                              row["training_sec"] for row in group),
                          "ft_stage_sec": item["label_generation_sec"] +
                              statistics.mean(row["training_sec"] for row in group),
                          "full_pool_epochs": [row["epochs_completed"] for row in group]})
    if len(records) != 9 or len(summaries) != 3:
        raise ValueError("L-FT three-system matrix incomplete")
    table = root / "outputs/result_tables/abok_q3_label_ft_v1.csv"
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = root / "outputs/ABOK_Q3_LABEL_FT_V1.md"
    lines = ["# ABok Q3: Full Extra-Label PM Fine-Tuning Sensitivity", "",
             "The L-FT arm starts from each seed's original PM checkpoint and",
             "updates all PM weights on every base and extra label. It uses",
             "the same extra-label generation pool and validation split as",
             "the frozen-backbone label arm. This is a more flexible label",
             "optimization interface with different model capacity from the",
             "near-matched correction arms; it is reported separately.", "",
             "| System | Extra labels | L-FT full-pool epochs | G MSE | Frozen-L MSE | L-FT MSE±SD | G residual | Frozen-L residual | L-FT residual±SD | G/L-FT stage s |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append("| " + " | ".join((row["system"],
            str(row["extra_label_count"]),
            "/".join(map(str, row["full_pool_epochs"])),
            f"{row['geometry_mse']:.6g}", f"{row['frozen_label_mse']:.6g}",
            f"{row['ft_mse_mean']:.6g}±{row['ft_mse_sample_sd']:.3g}",
            f"{row['geometry_residual']:.6g}",
            f"{row['frozen_label_residual']:.6g}",
            f"{row['ft_residual_mean']:.6g}±{row['ft_residual_sample_sd']:.3g}",
            f"{row['geometry_stage_sec']:.2f}/{row['ft_stage_sec']:.2f}")) + " |")
    lines.extend(["", "Stage adds generation and incremental training and",
                  "excludes shared PM pretraining. Training times are from",
                  "a separate device run; raw per-seed times are in the CSV.", ""])
    report.write_text("\n".join(lines))
    result = {"status": "PASS_ABOK_Q3_LABEL_FT_THREE_SYSTEM_NINE_SEED_REPLAY",
              "protocol_id": PROTOCOL, "records": records, "systems": summaries,
              "test_used_for_selection": False,
              "source_sha256": {"config": sha(config_path),
                                "all_labels_source": sha(root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/summary.json"),
                                "table": sha(table), "report": sha(report),
                                "runner_code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    summary = run(args.root, args.config, args.device)
    print(json.dumps({"status": summary["status"], "runs": len(summary["records"])}))


if __name__ == "__main__":
    main()
