"""Fixed-unique-volume sensitivity for the locked 24-center Q3 frontier."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from rebuttal import run_abok_shallow_water_extension as engine
from rebuttal.run_abok_q3_efficiency_frontier import STEMS, effective_config, sha


PROTOCOL = "ABOK_Q3_FIXED_VOLUME_V1"
SOURCE = "ABOK_Q3_EFFICIENCY_FRONTIER_V1"


def run(root: Path, source_root: Path, lock_path: Path, device: str) -> dict:
    lock = json.loads(lock_path.read_text())
    protocol = lock["protocol_id"]
    geometry_protocol = lock.get("geometry_model_protocol", SOURCE)
    if (protocol not in (PROTOCOL, "ABOK_Q3_FIXED_VOLUME_MAIN_V2") or
            lock["source_protocol"] != SOURCE or
            geometry_protocol not in (SOURCE, "ABOK_Q3_MAIN_AUXILIARY_V4") or
            lock["centers"] != 24 or lock["systems"] != list(STEMS) or
            lock["bank_seeds"] != [101, 202, 303] or
            lock["train_seeds"] != [0, 1, 2] or
            lock["base_labels_used"] != 750 or
            lock["extra_labels_used"] != 750 or
            lock["train_examples_per_epoch"] != 1500 or
            lock["optimizer_steps_per_epoch"] != 12 or
            lock["label_pool_policy"] != "fixed_volume_replacement" or
            lock["test_used_for_selection"]):
        raise ValueError("Fixed-volume protocol lock differs")
    frontier_lock = json.loads((root / "configs/abok_q3_efficiency_frontier_v1.json").read_text())
    frontier = json.loads((root / "rebuttal_runs" / SOURCE / "summary.json").read_text())
    by_system = {row["system"]: row for row in frontier["summary"] if row["centers"] == 24}
    engine.PROTOCOL = protocol
    out = root / "rebuttal_runs" / protocol
    out.mkdir(parents=True, exist_ok=True)
    seed_rows, system_rows = [], []
    for system_name in lock["systems"]:
        folder = root / "rebuttal_runs" / SOURCE / system_name / "24"
        model_folder = (folder if geometry_protocol == SOURCE else
                        root / "rebuttal_runs" / geometry_protocol / system_name)
        config = (effective_config(root, frontier_lock, system_name, 24)
                  if geometry_protocol == SOURCE else
                  json.loads((model_folder / "effective_config.json").read_text()))
        config.update({"label_pool_policy": lock["label_pool_policy"],
                       "fixed_label_seed": lock["fixed_label_seed"],
                       "learnable_layer_scale": geometry_protocol == SOURCE})
        system = engine.source_system(source_root, config)
        with np.load(folder / "dataset.npz", allow_pickle=False) as saved:
            data = {key: saved[key] for key in saved.files}
        with np.load(folder / "extra_labels.npz", allow_pickle=False) as saved:
            extra = {key: saved[key] for key in saved.files}
        selected = engine.fixed_volume_label_ids(
            len(data["q_train"]), len(extra["q"]), lock["fixed_label_seed"])
        if len(selected) != 1500 or len(np.unique(selected)) != 1500 or (
                np.count_nonzero(selected < 1500) != 750):
            raise ValueError("Fixed supervised set differs")
        by_bank = []
        for bank_seed in lock["bank_seeds"]:
            with np.load(folder / "geometry" / f"bank_{bank_seed}.npz",
                         allow_pickle=False) as saved:
                bank = {key: saved[key] for key in saved.files}
            bank["bank_seed"] = bank_seed
            bank["rank"] = int(bank["rank"])
            bank_rows = []
            for seed in lock["train_seeds"]:
                fixed_dir = model_folder / "runs/labels_fixed_volume" / str(bank_seed) / str(seed)
                result = engine.train_one(system, config, data, extra, bank,
                                          "labels", seed, device, fixed_dir)
                geo_dir = model_folder / "runs/geometry" / str(bank_seed) / str(seed)
                geo = json.loads((geo_dir / "metrics.json").read_text())
                if (result["protocol"] != protocol or result["train_count"] != 1500 or
                        result["optimizer_steps_per_epoch"] != 12 or
                        result["epochs_completed"] != 100 or
                        result["label_pool_policy"] != lock["label_pool_policy"] or
                        result["checkpoint_sha256"] != sha(fixed_dir / "checkpoint.pt") or
                        geo["checkpoint_sha256"] != sha(geo_dir / "checkpoint.pt") or
                        geo["train_count"] != 1500 or
                        geo["optimizer_steps_per_epoch"] != 12 or
                        geo["epochs_completed"] != 100 or
                        result["fixed_label_ids_sha256"] !=
                        hashlib.sha256(selected.astype(np.int64).tobytes()).hexdigest()):
                    raise ValueError(f"Fixed-volume run differs: {fixed_dir}")
                row = {"system": system_name, "bank_seed": bank_seed,
                       "train_seed": seed, "geometry_mse": geo["test_mse"],
                       "fixed_labels_mse": result["test_mse"],
                       "geometry_residual": geo["test_physical_residual_mean"],
                       "fixed_labels_residual": result["test_physical_residual_mean"],
                       "geometry_train_sec": geo["training_sec"],
                       "fixed_labels_train_sec": result["training_sec"],
                       "geometry_checkpoint_sha256": geo["checkpoint_sha256"],
                       "fixed_labels_checkpoint_sha256": result["checkpoint_sha256"]}
                seed_rows.append(row)
                bank_rows.append(row)
                print(json.dumps({"system": system_name, "bank": bank_seed,
                                  "seed": seed, "fixed_labels_mse": result["test_mse"]}),
                      flush=True)
            by_bank.append({key: statistics.mean(row[key] for row in bank_rows)
                            for key in ("geometry_mse", "fixed_labels_mse",
                                        "geometry_residual", "fixed_labels_residual",
                                        "geometry_train_sec", "fixed_labels_train_sec")})
        source = by_system[system_name]
        summary = {"system": system_name, "centers": 24,
                   "original_labels": 1500, "fixed_labels_used": 1500,
                   "extra_labels_generated": source["extra_label_count"],
                   "geometry_construction_sec": source["geometry_construction_sec_mean"],
                   "extra_label_generation_sec": source["extra_label_generation_sec"],
                   "fixed_label_ids_sha256": hashlib.sha256(
                       selected.astype(np.int64).tobytes()).hexdigest()}
        for key in by_bank[0]:
            values = [bank[key] for bank in by_bank]
            summary[key + "_mean"] = statistics.mean(values)
            summary[key + "_bank_sd"] = statistics.stdev(values)
        summary["geometry_stage_sec"] = (summary["geometry_construction_sec"] +
                                          summary["geometry_train_sec_mean"])
        summary["fixed_labels_stage_sec"] = (summary["extra_label_generation_sec"] +
                                              summary["fixed_labels_train_sec_mean"])
        system_rows.append(summary)
    if len(seed_rows) != 45 or len(system_rows) != 5:
        raise ValueError("Fixed-volume matrix incomplete")
    stem = ("abok_q3_fixed_volume_v1" if protocol == PROTOCOL else
            "abok_q3_fixed_volume_main_v2")
    table = root / "outputs/result_tables" / (stem + ".csv")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(seed_rows[0]))
        writer.writeheader()
        writer.writerows(seed_rows)
    lines = ["# ABok Q3 Fixed Supervised Volume", "",
             "24-center frontier, five systems, 3 center banks x 3 train seeds.",
             "The label arm locks 750 original and 750 fresh examples before",
             "training, then repeats exactly these 1500 examples each epoch.",
             "The geometry arm uses the same 1500 original examples; both arms",
             "use 12 updates/epoch, the same seed-matched PM backbone and",
             "validation-only checkpoint selection. Full extra-label generation",
             "time is charged even though only 750 fresh labels are trained on.",
             "This is a fixed-unique-volume sensitivity, not a claim about the",
             "unrestricted benefit of using every generated extra label.", "",
             "| System | Geometry s | Extra generated N/s | Stage G/L s | MSE G/L | Residual G/L |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in system_rows:
        lines.append("| " + " | ".join((row["system"],
            f"{row['geometry_construction_sec']:.3f}",
            f"{row['extra_labels_generated']}/{row['extra_label_generation_sec']:.3f}",
            f"{row['geometry_stage_sec']:.2f}/{row['fixed_labels_stage_sec']:.2f}",
            f"{row['geometry_mse_mean']:.6g}/{row['fixed_labels_mse_mean']:.6g}",
            f"{row['geometry_residual_mean']:.6g}/{row['fixed_labels_residual_mean']:.6g}")) + " |")
    report = root / "outputs" / (stem.upper() + ".md")
    report.write_text("\n".join(lines) + "\n")
    result = {"status": "PASS_FIXED_VOLUME_FIVE_SYSTEMS_45_PAIRED_RUNS",
              "protocol_id": protocol, "geometry_model_protocol": geometry_protocol,
              "rows": system_rows, "seed_rows": 45,
              "training_examples_per_arm_per_epoch": 1500,
              "optimizer_steps_per_arm_per_epoch": 12,
              "test_used_for_selection": False,
              "source_sha256": {"lock": sha(lock_path),
                                "frontier_summary": sha(root / "rebuttal_runs" / SOURCE /
                                                        "summary.json"),
                                "table": sha(table), "report": sha(report)}}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    print(json.dumps(run(args.root.resolve(), args.source_root.resolve(),
                         args.config.resolve(), args.device)["status"]))


if __name__ == "__main__":
    main()
