"""Prospective 24/48-center geometry-versus-label cost frontier."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from rebuttal import run_abok_shallow_water_extension as engine


PROTOCOL = "ABOK_Q3_EFFICIENCY_FRONTIER_V1"
STEMS = {
    "shallow_water_2d": "abok_shallow_water_extension_v1",
    "nonlinear_resistor_4x4": "abok_nonlinear_resistor_extension_v1",
    "allen_cahn_2d": "abok_allen_cahn_extension_v1",
    "reaction_transport_5x5": "abok_reaction_transport_extension_v1",
    "hydraulic_pipe_8x8": "abok_hydraulic_pipe_extension_v1",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def paths(root: Path, out: Path, system_name: str, centers: int) -> tuple[Path, Path]:
    folder = out / system_name / str(centers)
    return folder, root / "configs" / (STEMS[system_name] + ".json")


def effective_config(root: Path, lock: dict, system_name: str, centers: int) -> dict:
    base_path = root / "configs" / (STEMS[system_name] + ".json")
    spec = lock["systems"][system_name]
    if sha(base_path) != spec["base_config_sha256"]:
        raise ValueError(f"Base config differs: {system_name}")
    base = json.loads(base_path.read_text())
    if base["protocol_id"] != spec["base_protocol"]:
        raise ValueError(f"Base protocol differs: {system_name}")
    return {**base, "protocol_id": PROTOCOL,
            "centers_per_bank": centers,
            "geometry_batch_size": round(
                centers * lock["geometry_batch_fraction_of_centers"]),
            "source_scope": (base["source_scope"] +
                             f"; prospective {centers}-center efficiency frontier")}


def prepare(root: Path, source_root: Path, lock: dict, lock_path: Path,
            out: Path) -> list[dict]:
    manifests = []
    for system_name in lock["systems"]:
        for centers in lock["geometry_center_budgets"]:
            folder, base_path = paths(root, out, system_name, centers)
            config = effective_config(root, lock, system_name, centers)
            folder.mkdir(parents=True, exist_ok=True)
            config_path = folder / "effective_config.json"
            content = json.dumps(config, sort_keys=True, indent=2) + "\n"
            if config_path.exists() and config_path.read_text() != content:
                raise ValueError(f"Effective config changed: {config_path}")
            config_path.write_text(content)
            system = engine.source_system(source_root, config)
            engine.make_dataset(system, config, folder)
            original = root / "rebuttal_runs" / lock["systems"][system_name][
                "base_protocol"] / "dataset.npz"
            with np.load(folder / "dataset.npz", allow_pickle=False) as fresh, np.load(
                    original, allow_pickle=False) as previous:
                if any(not np.array_equal(fresh[key], previous[key]) for key in fresh.files):
                    raise ValueError(f"Budget sweep changed supervised data: {system_name}")
                data = {key: fresh[key] for key in fresh.files}
            geometry = [engine.make_geometry(system, config, data, folder / "geometry", seed)
                        for seed in lock["bank_seeds"]]
            labels = engine.make_extra_labels(system, config, folder, geometry)
            pm_hashes = {}
            for seed in lock["train_seeds"]:
                source = root / "rebuttal_runs" / lock["systems"][system_name][
                    "base_protocol"] / "runs/pm" / str(seed)
                target = folder / "runs/pm" / str(seed)
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_symlink():
                    if target.resolve() != source.resolve():
                        raise ValueError(f"PM warm source changed: {target}")
                elif target.exists():
                    raise FileExistsError(target)
                else:
                    target.symlink_to(source.resolve(), target_is_directory=True)
                pm_hashes[str(seed)] = sha(source / "checkpoint.pt")
            manifest = {"system": system_name, "centers": centers,
                        "geometry_batch_size": config["geometry_batch_size"],
                        "geometry_bank_sec": [row["construction_sec"] for row in geometry],
                        "geometry_bank_sha256": [row["bank_sha256"] for row in geometry],
                        "extra_label_count": labels["label_count"],
                        "extra_label_generation_sec": labels["label_generation_sec"],
                        "source_sha256": {"lock": sha(lock_path),
                                          "base_config": sha(base_path),
                                          "effective_config": sha(config_path),
                                          "dataset": sha(folder / "dataset.npz"),
                                          "extra_labels": sha(folder / "extra_labels.npz"),
                                          "pm_checkpoints": pm_hashes},
                        "test_used_for_selection": False}
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            manifests.append(manifest)
            print(json.dumps({"stage": "prepare", "system": system_name,
                              "centers": centers,
                              "geometry_sec_median": statistics.median(
                                  manifest["geometry_bank_sec"]),
                              "extra_labels": labels["label_count"]}), flush=True)
    summary = {"status": "PASS_LOCKED_FIVE_SYSTEM_TWO_BUDGET_PREPARATION",
               "budgets": manifests, "test_used_for_selection": False}
    out.mkdir(parents=True, exist_ok=True)
    (out / "prepare_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return manifests


def train(root: Path, source_root: Path, lock: dict, out: Path,
          device: str) -> list[dict]:
    engine.PROTOCOL = PROTOCOL
    completed = []
    for system_name in lock["systems"]:
        for centers in lock["geometry_center_budgets"]:
            folder, _ = paths(root, out, system_name, centers)
            config = effective_config(root, lock, system_name, centers)
            system = engine.source_system(source_root, config)
            with np.load(folder / "dataset.npz", allow_pickle=False) as saved:
                data = {key: saved[key] for key in saved.files}
            with np.load(folder / "extra_labels.npz", allow_pickle=False) as saved:
                extra = {key: saved[key] for key in saved.files}
            for bank_seed in lock["bank_seeds"]:
                with np.load(folder / "geometry" / f"bank_{bank_seed}.npz",
                             allow_pickle=False) as saved:
                    bank = {key: saved[key] for key in saved.files}
                bank["bank_seed"] = bank_seed
                bank["rank"] = int(bank["rank"])
                for variant in ("geometry", "labels"):
                    for seed in lock["train_seeds"]:
                        run_dir = folder / "runs" / variant / str(bank_seed) / str(seed)
                        row = engine.train_one(system, config, data, extra, bank,
                                               variant, seed, device, run_dir)
                        if row["checkpoint_sha256"] != sha(run_dir / "checkpoint.pt"):
                            raise ValueError(f"Budget-sweep checkpoint changed: {run_dir}")
                        completed.append({"system": system_name, "centers": centers,
                                          "variant": variant, "bank": bank_seed,
                                          "seed": seed, "mse": row["test_mse"]})
                        print(json.dumps(completed[-1]), flush=True)
    (out / "train_summary.json").write_text(json.dumps({
        "status": "COMPLETE_LOCKED_FIVE_SYSTEM_TWO_BUDGET_TRAINING",
        "runs": completed, "test_used_for_selection": False,
    }, indent=2) + "\n")
    return completed


def report(root: Path, lock: dict, lock_path: Path, out: Path,
           table: Path, markdown: Path) -> dict:
    prepared = json.loads((out / "prepare_summary.json").read_text())
    trained = json.loads((out / "train_summary.json").read_text())
    if (prepared["status"] != "PASS_LOCKED_FIVE_SYSTEM_TWO_BUDGET_PREPARATION" or
            trained["status"] != "COMPLETE_LOCKED_FIVE_SYSTEM_TWO_BUDGET_TRAINING" or
            len(prepared["budgets"]) != 10 or len(trained["runs"]) != 180):
        raise ValueError("Efficiency-frontier matrix incomplete")
    rows, summaries = [], []
    for system_name in lock["systems"]:
        for centers in lock["geometry_center_budgets"]:
            folder, _ = paths(root, out, system_name, centers)
            config = effective_config(root, lock, system_name, centers)
            manifest = json.loads((folder / "manifest.json").read_text())
            if (manifest["source_sha256"]["lock"] != sha(lock_path) or
                    manifest["source_sha256"]["dataset"] != sha(folder / "dataset.npz") or
                    manifest["source_sha256"]["extra_labels"] !=
                    sha(folder / "extra_labels.npz")):
                raise ValueError(f"Budget manifest changed: {folder}")
            by_seed_pm = {seed: json.loads((folder / "runs/pm" / str(seed) /
                                           "metrics.json").read_text())
                          for seed in lock["train_seeds"]}
            bank_outcomes = []
            for bank_index, bank_seed in enumerate(lock["bank_seeds"]):
                observed = {"bank_seed": bank_seed,
                            "geometry_sec": manifest["geometry_bank_sec"][bank_index]}
                for variant in ("geometry", "labels"):
                    bank_rows = []
                    for seed in lock["train_seeds"]:
                        run_dir = folder / "runs" / variant / str(bank_seed) / str(seed)
                        metrics = json.loads((run_dir / "metrics.json").read_text())
                        pm = by_seed_pm[seed]
                        if (metrics["checkpoint_sha256"] != sha(run_dir / "checkpoint.pt") or
                                metrics["protocol"] != PROTOCOL or
                                metrics["bank_seed"] != bank_seed or
                                metrics["seed"] != seed or
                                metrics["optimizer_steps_per_epoch"] != 12):
                            raise ValueError(f"Efficiency run differs: {run_dir}")
                        row = {"system": system_name, "centers": centers,
                               "bank_seed": bank_seed, "train_seed": seed,
                               "variant": variant,
                               "pm_mse": pm["test_mse"],
                               "pm_residual": pm["test_physical_residual_mean"],
                               "test_mse": metrics["test_mse"],
                               "test_residual": metrics["test_physical_residual_mean"],
                               "train_sec": metrics["training_sec"],
                               "best_epoch": metrics["best_epoch"],
                               "checkpoint_sha256": metrics["checkpoint_sha256"]}
                        rows.append(row)
                        bank_rows.append(row)
                    observed[f"{variant}_mse"] = statistics.mean(
                        row["test_mse"] for row in bank_rows)
                    observed[f"{variant}_residual"] = statistics.mean(
                        row["test_residual"] for row in bank_rows)
                    observed[f"{variant}_train_sec"] = statistics.mean(
                        row["train_sec"] for row in bank_rows)
                bank_outcomes.append(observed)
            geometry_time = statistics.mean(row["geometry_sec"] for row in bank_outcomes)
            label_time = manifest["extra_label_generation_sec"]
            summary = {"system": system_name, "centers": centers,
                       "geometry_batch_size": config["geometry_batch_size"],
                       "extra_label_count": manifest["extra_label_count"],
                       "geometry_construction_sec_mean": geometry_time,
                       "geometry_construction_sec_bank_sd": statistics.stdev(
                           row["geometry_sec"] for row in bank_outcomes),
                       "extra_label_generation_sec": label_time,
                       "label_to_geometry_generation_time_ratio": label_time / geometry_time,
                       "pm_mse_mean": statistics.mean(
                           item["test_mse"] for item in by_seed_pm.values()),
                       "pm_residual_mean": statistics.mean(
                           item["test_physical_residual_mean"]
                           for item in by_seed_pm.values())}
            for variant in ("geometry", "labels"):
                for metric in ("mse", "residual"):
                    values = [row[f"{variant}_{metric}"] for row in bank_outcomes]
                    summary[f"{variant}_{metric}_mean"] = statistics.mean(values)
                    summary[f"{variant}_{metric}_bank_sd"] = statistics.stdev(values)
                summary[f"{variant}_train_sec_mean"] = statistics.mean(
                    row[f"{variant}_train_sec"] for row in bank_outcomes)
            summary["geometry_stage_sec"] = (geometry_time +
                                             summary["geometry_train_sec_mean"])
            summary["labels_stage_sec"] = (label_time +
                                           summary["labels_train_sec_mean"])
            summary["geometry_vs_labels_mse_gain_pct"] = 100 * (
                1 - summary["geometry_mse_mean"] / summary["labels_mse_mean"])
            summary["geometry_vs_labels_residual_gain_pct"] = 100 * (
                1 - summary["geometry_residual_mean"] /
                summary["labels_residual_mean"])
            summary["geometry_vs_pm_mse_gain_pct"] = 100 * (
                1 - summary["geometry_mse_mean"] / summary["pm_mse_mean"])
            summaries.append(summary)
    if len(rows) != 180 or len(summaries) != 10:
        raise ValueError("Efficiency frontier row count differs")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# ABok Q3 Efficiency Frontier: Two Predeclared Budgets", "",
             "Five systems were tested at both 24 and 48 train-only centers, with",
             "three independent banks and paired seeds 0/1/2. Supervised data and",
             "seed-matched PM checkpoints are identical to the earlier 96-center",
             "protocol. The geometry-target batch is half the center count.",
             "Extra-label counts were set by same-host physical-generation pilots",
             "before model testing. Both arms use 12 optimizer updates per epoch",
             "and validation-only selection. All ten system/budget rows are reported.",
             "MSE and residual are means across the three bank means; SD is the",
             "sample SD across banks. Positive gain means geometry is lower error.",
             "", "| System | Centers | Geometry s | Extra labels N/s | Stage G/L s | PM MSE | Geometry MSE±bank SD | Labels MSE±bank SD | Geometry vs labels MSE gain (%) | Geometry/labels residual |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append("| " + " | ".join((
            row["system"], str(row["centers"]),
            f"{row['geometry_construction_sec_mean']:.3f}",
            f"{row['extra_label_count']}/{row['extra_label_generation_sec']:.3f}",
            f"{row['geometry_stage_sec']:.2f}/{row['labels_stage_sec']:.2f}",
            f"{row['pm_mse_mean']:.6g}",
            f"{row['geometry_mse_mean']:.6g}±{row['geometry_mse_bank_sd']:.3g}",
            f"{row['labels_mse_mean']:.6g}±{row['labels_mse_bank_sd']:.3g}",
            f"{row['geometry_vs_labels_mse_gain_pct']:.2f}",
            f"{row['geometry_residual_mean']:.6g}/{row['labels_residual_mean']:.6g}")) + " |")
    lines.extend(["", "Stage includes fresh geometry or label generation plus the",
                  "incremental adapter training time, excluding common PM pretraining.",
                  "The construction and label arms use the same model capacity and",
                  "per-epoch update count, while geometry adds physical rho/pi targets.",
                  "Matched wall time is not equal nominal solver/JVP/RHS operations.",
                  "All seed-level outcomes and checkpoint hashes are in the CSV.", ""])
    markdown.parent.mkdir(parents=True, exist_ok=True)
    markdown.write_text("\n".join(lines))
    result = {"status": "PASS_LOCKED_Q3_FIVE_SYSTEM_TWO_BUDGET_FRONTIER",
              "protocol_id": PROTOCOL, "summary": summaries,
              "seed_rows": len(rows), "system_budget_rows": len(summaries),
              "geometry_mse_better_rows": sum(
                  row["geometry_vs_labels_mse_gain_pct"] > 0 for row in summaries),
              "geometry_dual_metric_better_rows": sum(
                  row["geometry_vs_labels_mse_gain_pct"] > 0 and
                  row["geometry_vs_labels_residual_gain_pct"] > 0
                  for row in summaries),
              "geometry_lower_stage_time_rows": sum(
                  row["geometry_stage_sec"] < row["labels_stage_sec"]
                  for row in summaries),
              "test_used_for_selection": False,
              "source_sha256": {"lock": sha(lock_path), "code": sha(Path(__file__)),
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
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--stage", choices=("prepare", "train", "report", "all"), default="all")
    args = parser.parse_args()
    root, source_root, config_path, table, markdown = (path.resolve() for path in
        (args.root, args.source_root, args.config, args.table, args.report))
    lock = json.loads(config_path.read_text())
    if (lock["protocol_id"] != PROTOCOL or
            set(lock["systems"]) != set(STEMS) or
            lock["geometry_center_budgets"] != [24, 48] or
            lock["bank_seeds"] != [101, 202, 303] or
            lock["train_seeds"] != [0, 1, 2] or
            lock["test_used_for_selection"] or not lock["all_rows_reported"]):
        raise ValueError("Efficiency frontier lock differs")
    out = root / "rebuttal_runs" / PROTOCOL
    if args.stage in ("prepare", "all"):
        prepare(root, source_root, lock, config_path, out)
    if args.stage in ("train", "all"):
        train(root, source_root, lock, out, args.device)
    if args.stage in ("report", "all"):
        result = report(root, lock, config_path, out, table, markdown)
        print(json.dumps({"status": result["status"],
                          "rows": result["system_budget_rows"],
                          "geometry_mse_better_rows": result["geometry_mse_better_rows"]},
                         indent=2))


if __name__ == "__main__":
    main()
