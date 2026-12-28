"""Evaluate fixed nonzero layer modulation on the 24-center cost frontier."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal import run_abok_shallow_water_extension as engine
from rebuttal.run_abok_q3_efficiency_frontier import STEMS


PROTOCOL = "ABOK_Q3_ACTIVE_MODULATION_V2"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_folder(root: Path, system: str) -> Path:
    return root / "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1" / system / "24"


def prepare(root: Path, lock: dict, lock_path: Path, out: Path) -> list[dict]:
    source_config = root / "configs/abok_q3_efficiency_frontier_v1.json"
    source_summary = root / "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1/summary.json"
    if (sha(source_config) != lock["source_frontier_config_sha256"] or
            sha(source_summary) != lock["source_frontier_summary_sha256"]):
        raise ValueError("Original 24-center frontier changed")
    summaries = []
    for system in lock["systems"]:
        source = source_folder(root, system)
        source_manifest = json.loads((source / "manifest.json").read_text())
        source_effective = source / "effective_config.json"
        config = json.loads(source_effective.read_text())
        if (source_manifest["centers"] != 24 or
                source_manifest["source_sha256"]["dataset"] !=
                sha(source / "dataset.npz") or
                source_manifest["source_sha256"]["extra_labels"] !=
                sha(source / "extra_labels.npz") or
                len(source_manifest["geometry_bank_sha256"]) != 3):
            raise ValueError(f"Source center/data assets differ: {system}")
        target = out / system
        target.mkdir(parents=True, exist_ok=True)
        effective = {**config, "protocol_id": PROTOCOL,
                     "adapter_scale": lock["adapter_scale"],
                     "learnable_layer_scale": lock["learnable_layer_scale"],
                     "source_scope": config["source_scope"] +
                     "; matched fixed nonzero layer-scale sensitivity"}
        effective_path = target / "effective_config.json"
        content = json.dumps(effective, sort_keys=True, indent=2) + "\n"
        if effective_path.exists() and effective_path.read_text() != content:
            raise ValueError(f"Revised config changed: {system}")
        effective_path.write_text(content)
        pm_hashes = {}
        for seed in lock["train_seeds"]:
            source_pm = source / "runs/pm" / str(seed)
            warm = target / "runs/pm" / str(seed)
            warm.parent.mkdir(parents=True, exist_ok=True)
            if warm.is_symlink():
                if warm.resolve() != source_pm.resolve():
                    raise ValueError(f"Warm PM link changed: {warm}")
            elif warm.exists():
                raise FileExistsError(warm)
            else:
                warm.symlink_to(source_pm.resolve(), target_is_directory=True)
            pm_hashes[str(seed)] = sha(source_pm / "checkpoint.pt")
        summary = {"system": system, "centers": 24,
                   "geometry_bank_sec": source_manifest["geometry_bank_sec"],
                   "extra_label_count": source_manifest["extra_label_count"],
                   "extra_label_generation_sec":
                       source_manifest["extra_label_generation_sec"],
                   "source_sha256": {"lock": sha(lock_path),
                                     "frontier_effective_config": sha(source_effective),
                                     "effective_config": sha(effective_path),
                                     "dataset": sha(source / "dataset.npz"),
                                     "extra_labels": sha(source / "extra_labels.npz"),
                                     "pm_checkpoints": pm_hashes},
                   "test_used_for_selection": False}
        (target / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        summaries.append(summary)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prepare_summary.json").write_text(json.dumps({
        "status": "PASS_FIXED_MODULATION_FIVE_SYSTEM_PREPARATION",
        "systems": summaries, "test_used_for_selection": False,
    }, indent=2) + "\n")
    return summaries


def train(root: Path, source_root: Path, lock: dict,
          out: Path) -> list[dict]:
    engine.PROTOCOL = PROTOCOL
    rows = []
    for system in lock["systems"]:
        source = source_folder(root, system)
        config = json.loads((out / system / "effective_config.json").read_text())
        system_impl = engine.source_system(source_root, config)
        with np.load(source / "dataset.npz", allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
        with np.load(source / "extra_labels.npz", allow_pickle=False) as saved:
            extra = {key: saved[key] for key in saved.files}
        for bank_seed in lock["bank_seeds"]:
            with np.load(source / "geometry" / f"bank_{bank_seed}.npz",
                         allow_pickle=False) as saved:
                bank = {key: saved[key] for key in saved.files}
            bank["bank_seed"] = bank_seed
            bank["rank"] = int(bank["rank"])
            for variant in lock["variants"]:
                for seed in lock["train_seeds"]:
                    run_dir = out / system / "runs" / variant / str(bank_seed) / str(seed)
                    metrics = engine.train_one(system_impl, config, data, extra,
                                               bank, variant, seed,
                                               lock["training_device"], run_dir)
                    state = torch.load(run_dir / "checkpoint.pt", map_location="cpu",
                                       weights_only=True)["state_dict"]
                    if "layer_scale" in state:
                        raise ValueError(f"Fixed nonzero modulation was not executed: {run_dir}")
                    if (metrics["checkpoint_sha256"] != sha(run_dir / "checkpoint.pt") or
                            metrics["optimizer_steps_per_epoch"] != 12):
                        raise ValueError(f"Strong-modulation run differs: {run_dir}")
                    row = {"system": system, "bank_seed": bank_seed,
                           "variant": variant, "train_seed": seed,
                           "test_mse": metrics["test_mse"],
                           "test_residual": metrics["test_physical_residual_mean"],
                           "training_sec": metrics["training_sec"],
                           "checkpoint_sha256": metrics["checkpoint_sha256"]}
                    rows.append(row)
                    print(json.dumps(row), flush=True)
    (out / "train_summary.json").write_text(json.dumps({
        "status": "COMPLETE_FIXED_MODULATION_FIVE_SYSTEM_TRAINING",
        "runs": rows, "test_used_for_selection": False,
    }, indent=2) + "\n")
    return rows


def report(root: Path, lock: dict, lock_path: Path, out: Path,
           table: Path, markdown: Path) -> dict:
    preparation = json.loads((out / "prepare_summary.json").read_text())
    training = json.loads((out / "train_summary.json").read_text())
    frontier = json.loads((root / "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1" /
                           "summary.json").read_text())
    if (preparation["status"] != "PASS_FIXED_MODULATION_FIVE_SYSTEM_PREPARATION" or
            training["status"] != "COMPLETE_FIXED_MODULATION_FIVE_SYSTEM_TRAINING" or
            len(preparation["systems"]) != 5 or len(training["runs"]) != 90):
        raise ValueError("Strong-modulation matrix incomplete")
    prior = {row["system"]: row for row in frontier["summary"] if row["centers"] == 24}
    all_rows, summaries = [], []
    for system in lock["systems"]:
        source = source_folder(root, system)
        manifest = json.loads((out / system / "manifest.json").read_text())
        config_path = out / system / "effective_config.json"
        if (manifest["source_sha256"]["lock"] != sha(lock_path) or
                manifest["source_sha256"]["effective_config"] != sha(config_path)):
            raise ValueError(f"Strong-modulation config differs: {system}")
        pm = {seed: json.loads((out / system / "runs/pm" / str(seed) /
                                "metrics.json").read_text())
              for seed in lock["train_seeds"]}
        bank_means = []
        for index, bank in enumerate(lock["bank_seeds"]):
            aggregate = {"bank_seed": bank,
                         "geometry_build_sec": manifest["geometry_bank_sec"][index]}
            for variant in lock["variants"]:
                seed_rows = []
                for seed in lock["train_seeds"]:
                    folder = out / system / "runs" / variant / str(bank) / str(seed)
                    metrics = json.loads((folder / "metrics.json").read_text())
                    if (metrics["checkpoint_sha256"] != sha(folder / "checkpoint.pt") or
                            metrics["protocol"] != PROTOCOL or
                            metrics["test_used_for_selection"]):
                        raise ValueError(f"Strong-modulation checkpoint differs: {folder}")
                    row = {"system": system, "bank_seed": bank,
                           "train_seed": seed, "variant": variant,
                           "pm_mse": pm[seed]["test_mse"],
                           "pm_residual": pm[seed]["test_physical_residual_mean"],
                           "test_mse": metrics["test_mse"],
                           "test_residual": metrics["test_physical_residual_mean"],
                           "train_sec": metrics["training_sec"],
                           "best_epoch": metrics["best_epoch"],
                           "checkpoint_sha256": metrics["checkpoint_sha256"]}
                    all_rows.append(row)
                    seed_rows.append(row)
                for metric in ("test_mse", "test_residual", "train_sec"):
                    aggregate[f"{variant}_{metric}"] = statistics.mean(
                        row[metric] for row in seed_rows)
            bank_means.append(aggregate)
        summary = {"system": system, "centers": 24,
                   "layer_scale_mode": "fixed_one",
                   "training_device": lock["training_device"],
                   "geometry_build_sec": statistics.mean(
                       row["geometry_build_sec"] for row in bank_means),
                   "extra_label_count": manifest["extra_label_count"],
                   "extra_label_generation_sec": manifest["extra_label_generation_sec"],
                   "pm_mse": statistics.mean(row["test_mse"] for row in pm.values()),
                   "pm_residual": statistics.mean(
                       row["test_physical_residual_mean"] for row in pm.values())}
        for variant in lock["variants"]:
            for metric in ("test_mse", "test_residual", "train_sec"):
                values = [row[f"{variant}_{metric}"] for row in bank_means]
                summary[f"{variant}_{metric}_mean"] = statistics.mean(values)
                summary[f"{variant}_{metric}_bank_sd"] = statistics.stdev(values)
        summary["geometry_stage_sec"] = (summary["geometry_build_sec"] +
                                         summary["geometry_train_sec_mean"])
        summary["labels_stage_sec"] = (summary["extra_label_generation_sec"] +
                                       summary["labels_train_sec_mean"])
        summary["geometry_vs_labels_mse_gain_pct"] = 100 * (
            1 - summary["geometry_test_mse_mean"] / summary["labels_test_mse_mean"])
        summary["geometry_vs_labels_residual_gain_pct"] = 100 * (
            1 - summary["geometry_test_residual_mean"] /
            summary["labels_test_residual_mean"])
        summary["geometry_mse_change_from_zero_init_pct"] = 100 * (
            1 - summary["geometry_test_mse_mean"] /
            prior[system]["geometry_mse_mean"])
        summary["labels_mse_change_from_zero_init_pct"] = 100 * (
            1 - summary["labels_test_mse_mean"] /
            prior[system]["labels_mse_mean"])
        summaries.append(summary)
    if len(all_rows) != 90 or len(summaries) != 5:
        raise ValueError("Strong-modulation result matrix incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    lines = ["# ABok Active Layer-Wise Modulation Sensitivity", "",
             "This prespecified protocol reuses exactly the five-system 24-center",
             "supervised splits, geometry banks, extra-label pools and seed-matched PM",
             "checkpoints. Both arms use the same dual-subspace adapter, 100-epoch cap,",
             "12 updates per epoch, and CPU one-thread training. The only new model",
             "setting is fixed nonzero layer modulation instead of a learnable scale",
             "initialized at zero. The physical arm retains rho/pi targets, while the",
             "label arm retains its matched nonphysical projector and extra labels.",
             "The protocol is a sensitivity analysis, not a historical checkpoint",
             "replay of the submitted Full cohort. All banks and seeds are reported.", "",
             "| System | Geometry/label stage s | Geometry MSE±bank SD | Label MSE±bank SD | Geometry vs labels MSE gain (%) | Geometry/label residual | Geometry MSE change vs zero-init (%) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append("| " + " | ".join((row["system"],
            f"{row['geometry_stage_sec']:.2f}/{row['labels_stage_sec']:.2f}",
            f"{row['geometry_test_mse_mean']:.6g}±{row['geometry_test_mse_bank_sd']:.3g}",
            f"{row['labels_test_mse_mean']:.6g}±{row['labels_test_mse_bank_sd']:.3g}",
            f"{row['geometry_vs_labels_mse_gain_pct']:.2f}",
            f"{row['geometry_test_residual_mean']:.6g}/"
            f"{row['labels_test_residual_mean']:.6g}",
            f"{row['geometry_mse_change_from_zero_init_pct']:.2f}")) + " |")
    lines.extend(["", "Positive gain denotes lower geometry error; a positive",
                  "zero-initialization change denotes improvement over the original",
                  "24-center geometry run. Since the model setting changed, these",
                  "numbers are a separately identified revised-protocol sensitivity",
                  "and do not replace the historical paper cohort.", ""])
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines))
    result = {"status": "PASS_ACTIVE_LAYERWISE_MODULATION_FIVE_SYSTEM_SENSITIVITY",
              "systems": summaries, "runs": len(all_rows),
              "geometry_mse_better_systems": sum(
                  row["geometry_vs_labels_mse_gain_pct"] > 0 for row in summaries),
              "geometry_residual_better_systems": sum(
                  row["geometry_vs_labels_residual_gain_pct"] > 0
                  for row in summaries),
              "geometry_lower_stage_time_systems": sum(
                  row["geometry_stage_sec"] < row["labels_stage_sec"]
                  for row in summaries),
              "test_used_for_selection": False,
              "source_sha256": {"lock": sha(lock_path),
                                "frontier_summary": sha(
                                    root / "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1/summary.json"),
                                "table": sha(table), "report": sha(markdown),
                                "code": sha(Path(__file__))}}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "train", "report", "all"), default="all")
    args = parser.parse_args()
    root, source_root, config_path, table, markdown = (path.resolve() for path in
        (args.root, args.source_root, args.config, args.table, args.report))
    lock = json.loads(config_path.read_text())
    if (lock["protocol_id"] != PROTOCOL or lock["systems"] != list(STEMS) or
            lock["geometry_centers"] != 24 or lock["bank_seeds"] != [101, 202, 303] or
            lock["train_seeds"] != [0, 1, 2] or lock["variants"] != ["geometry", "labels"] or
            lock["learnable_layer_scale"] or lock["adapter_scale"] != 0.1 or
            lock["training_device"] != "cpu" or lock["test_used_for_selection"]):
        raise ValueError("Fixed-modulation protocol lock differs")
    out = root / "rebuttal_runs" / PROTOCOL
    if args.stage in ("prepare", "all"):
        summaries = prepare(root, lock, config_path, out)
        print(json.dumps({"stage": "prepare", "systems": len(summaries)}))
    if args.stage in ("train", "all"):
        rows = train(root, source_root, lock, out)
        print(json.dumps({"stage": "train", "runs": len(rows)}))
    if args.stage in ("report", "all"):
        result = report(root, lock, config_path, out, table, markdown)
        print(json.dumps({"status": result["status"],
                          "geometry_mse_better_systems":
                          result["geometry_mse_better_systems"]}, indent=2))


if __name__ == "__main__":
    main()
