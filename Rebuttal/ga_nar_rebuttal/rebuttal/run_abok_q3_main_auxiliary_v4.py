"""Paper-main auxiliary-weight sensitivity with paired fixed-scale controls."""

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


PROTOCOL = "ABOK_Q3_MAIN_AUXILIARY_V4"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_paths(root: Path, system: str) -> tuple[Path, Path]:
    frontier = root / "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1" / system / "24"
    v3 = root / "rebuttal_runs/ABOK_Q3_ACTIVE_MODULATION_V3" / system
    return frontier, v3


def prepare(root: Path, lock: dict, lock_path: Path, out: Path) -> list[dict]:
    v3_summary = root / "rebuttal_runs/ABOK_Q3_ACTIVE_MODULATION_V3/summary.json"
    v3_config = root / "configs/abok_q3_active_modulation_v3.json"
    if (sha(v3_summary) != lock["source_model_summary_sha256"] or
            sha(v3_config) != lock["source_model_config_sha256"]):
        raise ValueError("V3 model source differs")
    prepared = []
    for system in lock["systems"]:
        frontier, v3 = source_paths(root, system)
        config = json.loads((v3 / "effective_config.json").read_text())
        if config["learnable_layer_scale"] or config["centers_per_bank"] != 24:
            raise ValueError(f"V3 model configuration differs: {system}")
        effective = {**config, "protocol_id": PROTOCOL,
                     "rho_loss_weight": lock["rho_loss_weight"],
                     "pi_loss_weight": lock["pi_loss_weight"],
                     "source_scope": config["source_scope"] +
                     "; paper-main auxiliary weights"}
        folder = out / system
        folder.mkdir(parents=True, exist_ok=True)
        config_path = folder / "effective_config.json"
        content = json.dumps(effective, indent=2, sort_keys=True) + "\n"
        if config_path.exists() and config_path.read_text() != content:
            raise ValueError(f"V4 effective config changed: {system}")
        config_path.write_text(content)
        warm_hashes = {}
        label_hashes = {}
        for seed in lock["train_seeds"]:
            source_pm = v3 / "runs/pm" / str(seed)
            target_pm = folder / "runs/pm" / str(seed)
            target_pm.parent.mkdir(parents=True, exist_ok=True)
            if target_pm.is_symlink():
                if target_pm.resolve() != source_pm.resolve():
                    raise ValueError(f"PM source changed: {target_pm}")
            elif target_pm.exists():
                raise FileExistsError(target_pm)
            else:
                target_pm.symlink_to(source_pm.resolve(), target_is_directory=True)
            warm_hashes[str(seed)] = sha(source_pm / "checkpoint.pt")
        for bank in lock["bank_seeds"]:
            for seed in lock["train_seeds"]:
                source_label = v3 / "runs/labels" / str(bank) / str(seed)
                target_label = folder / "runs/labels" / str(bank) / str(seed)
                target_label.parent.mkdir(parents=True, exist_ok=True)
                if target_label.is_symlink():
                    if target_label.resolve() != source_label.resolve():
                        raise ValueError(f"Label-arm source changed: {target_label}")
                elif target_label.exists():
                    raise FileExistsError(target_label)
                else:
                    target_label.symlink_to(source_label.resolve(),
                                            target_is_directory=True)
                label_hashes[f"{bank}/{seed}"] = sha(source_label / "checkpoint.pt")
        source_manifest = json.loads((frontier / "manifest.json").read_text())
        manifest = {"system": system, "centers": 24,
                    "geometry_bank_sec": source_manifest["geometry_bank_sec"],
                    "extra_label_count": source_manifest["extra_label_count"],
                    "extra_label_generation_sec":
                        source_manifest["extra_label_generation_sec"],
                    "source_sha256": {"lock": sha(lock_path),
                                      "effective_config": sha(config_path),
                                      "dataset": sha(frontier / "dataset.npz"),
                                      "extra_labels": sha(frontier / "extra_labels.npz"),
                                      "pm_checkpoints": warm_hashes,
                                      "reused_label_checkpoints": label_hashes},
                    "test_used_for_selection": False}
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        prepared.append(manifest)
    out.mkdir(parents=True, exist_ok=True)
    (out / "prepare_summary.json").write_text(json.dumps({
        "status": "PASS_PAPER_MAIN_AUXILIARY_FIVE_SYSTEM_PREPARATION",
        "systems": prepared, "test_used_for_selection": False,
    }, indent=2) + "\n")
    return prepared


def train(root: Path, source_root: Path, lock: dict, out: Path) -> list[dict]:
    engine.PROTOCOL = PROTOCOL
    rows = []
    for system in lock["systems"]:
        frontier, _ = source_paths(root, system)
        config = json.loads((out / system / "effective_config.json").read_text())
        implementation = engine.source_system(source_root, config)
        with np.load(frontier / "dataset.npz", allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}
        with np.load(frontier / "extra_labels.npz", allow_pickle=False) as labels:
            extra = {key: labels[key] for key in labels.files}
        for bank in lock["bank_seeds"]:
            with np.load(frontier / "geometry" / f"bank_{bank}.npz",
                         allow_pickle=False) as data:
                targets = {key: data[key] for key in data.files}
            targets["bank_seed"] = bank
            targets["rank"] = int(targets["rank"])
            for seed in lock["train_seeds"]:
                folder = out / system / "runs/geometry" / str(bank) / str(seed)
                metrics = engine.train_one(implementation, config, arrays, extra,
                                           targets, "geometry", seed,
                                           lock["training_device"], folder)
                checkpoint = folder / "checkpoint.pt"
                state = torch.load(checkpoint, map_location="cpu",
                                   weights_only=True)["state_dict"]
                if ("layer_scale" in state or
                        metrics["checkpoint_sha256"] != sha(checkpoint) or
                        metrics["protocol"] != PROTOCOL or
                        metrics["optimizer_steps_per_epoch"] != 12):
                    raise ValueError(f"V4 physical checkpoint differs: {folder}")
                row = {"system": system, "bank_seed": bank, "train_seed": seed,
                       "test_mse": metrics["test_mse"],
                       "test_residual": metrics["test_physical_residual_mean"],
                       "train_sec": metrics["training_sec"],
                       "checkpoint_sha256": metrics["checkpoint_sha256"]}
                rows.append(row)
                print(json.dumps(row), flush=True)
    (out / "train_summary.json").write_text(json.dumps({
        "status": "COMPLETE_PAPER_MAIN_AUXILIARY_FIVE_SYSTEM_GEOMETRY",
        "runs": rows, "test_used_for_selection": False,
    }, indent=2) + "\n")
    return rows


def report(root: Path, lock: dict, lock_path: Path, out: Path,
           table: Path, markdown: Path) -> dict:
    prepared = json.loads((out / "prepare_summary.json").read_text())
    trained = json.loads((out / "train_summary.json").read_text())
    if (prepared["status"] != "PASS_PAPER_MAIN_AUXILIARY_FIVE_SYSTEM_PREPARATION" or
            trained["status"] != "COMPLETE_PAPER_MAIN_AUXILIARY_FIVE_SYSTEM_GEOMETRY" or
            len(prepared["systems"]) != 5 or len(trained["runs"]) != 45):
        raise ValueError("V4 five-system matrix incomplete")
    rows, summaries = [], []
    for system in lock["systems"]:
        manifest = json.loads((out / system / "manifest.json").read_text())
        config_path = out / system / "effective_config.json"
        if (manifest["source_sha256"]["lock"] != sha(lock_path) or
                manifest["source_sha256"]["effective_config"] != sha(config_path)):
            raise ValueError(f"V4 effective configuration changed: {system}")
        pm = {seed: json.loads((out / system / "runs/pm" / str(seed) /
                                "metrics.json").read_text())
              for seed in lock["train_seeds"]}
        banks = []
        for index, bank in enumerate(lock["bank_seeds"]):
            bank_row = {"bank_seed": bank,
                        "geometry_build_sec": manifest["geometry_bank_sec"][index]}
            for variant in ("geometry", "labels"):
                selected = []
                for seed in lock["train_seeds"]:
                    folder = out / system / "runs" / variant / str(bank) / str(seed)
                    metrics = json.loads((folder / "metrics.json").read_text())
                    checkpoint = folder / "checkpoint.pt"
                    expected = (PROTOCOL if variant == "geometry" else
                                lock["source_model_protocol"])
                    if (metrics["checkpoint_sha256"] != sha(checkpoint) or
                            metrics["protocol"] != expected or
                            metrics["test_used_for_selection"]):
                        raise ValueError(f"V4 model source differs: {folder}")
                    row = {"system": system, "bank_seed": bank,
                           "train_seed": seed, "variant": variant,
                           "pm_mse": pm[seed]["test_mse"],
                           "pm_residual": pm[seed]["test_physical_residual_mean"],
                           "test_mse": metrics["test_mse"],
                           "test_residual": metrics["test_physical_residual_mean"],
                           "train_sec": metrics["training_sec"],
                           "checkpoint_sha256": metrics["checkpoint_sha256"]}
                    rows.append(row)
                    selected.append(row)
                for field in ("test_mse", "test_residual", "train_sec"):
                    bank_row[f"{variant}_{field}"] = statistics.mean(
                        row[field] for row in selected)
            banks.append(bank_row)
        summary = {"system": system, "centers": 24,
                   "rho_loss_weight": lock["rho_loss_weight"],
                   "pi_loss_weight": lock["pi_loss_weight"],
                   "geometry_build_sec": statistics.mean(
                       row["geometry_build_sec"] for row in banks),
                   "extra_label_count": manifest["extra_label_count"],
                   "extra_label_generation_sec":
                       manifest["extra_label_generation_sec"],
                   "pm_mse": statistics.mean(row["test_mse"] for row in pm.values())}
        for variant in ("geometry", "labels"):
            for field in ("test_mse", "test_residual", "train_sec"):
                values = [row[f"{variant}_{field}"] for row in banks]
                summary[f"{variant}_{field}_mean"] = statistics.mean(values)
                summary[f"{variant}_{field}_bank_sd"] = statistics.stdev(values)
        summary["geometry_stage_sec"] = (summary["geometry_build_sec"] +
                                         summary["geometry_train_sec_mean"])
        summary["labels_stage_sec"] = (summary["extra_label_generation_sec"] +
                                       summary["labels_train_sec_mean"])
        summary["geometry_vs_labels_mse_gain_pct"] = 100 * (
            1 - summary["geometry_test_mse_mean"] /
            summary["labels_test_mse_mean"])
        summary["geometry_vs_labels_residual_gain_pct"] = 100 * (
            1 - summary["geometry_test_residual_mean"] /
            summary["labels_test_residual_mean"])
        summaries.append(summary)
    if len(rows) != 90 or len(summaries) != 5:
        raise ValueError("V4 paired model matrix incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# ABok Paper-Main Auxiliary-Weight Sensitivity", "",
             "The five physical-system geometry arms were retrained with the paper-main",
             "launcher weights lambda_rho=lambda_pi=0.5. They reuse V3's fixed nonzero",
             "layer modulation, same 24-center banks, supervised split, seed-matched PM",
             "and 100-epoch validation rule. V3 extra-label arms have the same architecture",
             "and data budget and are reused with their training time and checkpoint hashes.",
             "All 45 geometry and 45 paired label outcomes are retained. This is a",
             "separate sensitivity protocol, not a historical Full-checkpoint replay.", "",
             "| System | Geometry/label stage s | Geometry MSE±bank SD | Label MSE±bank SD | Geometry vs label MSE gain (%) | Geometry/label physical residual |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append("| " + " | ".join((row["system"],
            f"{row['geometry_stage_sec']:.2f}/{row['labels_stage_sec']:.2f}",
            f"{row['geometry_test_mse_mean']:.6g}±{row['geometry_test_mse_bank_sd']:.3g}",
            f"{row['labels_test_mse_mean']:.6g}±{row['labels_test_mse_bank_sd']:.3g}",
            f"{row['geometry_vs_labels_mse_gain_pct']:.2f}",
            f"{row['geometry_test_residual_mean']:.6g}/"
            f"{row['labels_test_residual_mean']:.6g}")) + " |")
    lines.extend(["", "A positive gain means geometry has lower error. Stage time",
                  "includes the originally measured physical construction or label",
                  "generation plus each arm's single-thread CPU incremental training.",
                  "The label arm's prior training time is counted despite checkpoint",
                  "reuse in this sensitivity analysis. All seed rows and hashes are in CSV.", ""])
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines))
    result = {"status": "PASS_PAPER_MAIN_AUXILIARY_FIVE_SYSTEM_SENSITIVITY",
              "systems": summaries, "paired_model_rows": len(rows),
              "new_geometry_runs": 45,
              "geometry_mse_better_systems": sum(
                  row["geometry_vs_labels_mse_gain_pct"] > 0 for row in summaries),
              "geometry_residual_better_systems": sum(
                  row["geometry_vs_labels_residual_gain_pct"] > 0
                  for row in summaries),
              "geometry_lower_stage_time_systems": sum(
                  row["geometry_stage_sec"] < row["labels_stage_sec"]
                  for row in summaries),
              "test_used_for_selection": False,
              "source_sha256": {"lock": sha(lock_path), "code": sha(Path(__file__)),
                                "source_v3_summary": sha(
                                    root / "rebuttal_runs/ABOK_Q3_ACTIVE_MODULATION_V3/summary.json"),
                                "table": sha(table), "report": sha(markdown)}}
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
    if (lock["protocol_id"] != PROTOCOL or
            lock["source_model_protocol"] != "ABOK_Q3_ACTIVE_MODULATION_V3" or
            lock["systems"] != list(STEMS) or lock["geometry_centers"] != 24 or
            lock["bank_seeds"] != [101, 202, 303] or
            lock["train_seeds"] != [0, 1, 2] or
            lock["rho_loss_weight"] != 0.5 or lock["pi_loss_weight"] != 0.5 or
            lock["learnable_layer_scale"] or lock["training_device"] != "cpu" or
            lock["test_used_for_selection"]):
        raise ValueError("Paper-main auxiliary sensitivity lock differs")
    out = root / "rebuttal_runs" / PROTOCOL
    if args.stage in ("prepare", "all"):
        prepared = prepare(root, lock, config_path, out)
        print(json.dumps({"stage": "prepare", "systems": len(prepared)}))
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
