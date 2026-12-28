"""Capture per-seed Table 1 metrics while running the archived builder."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import time
from pathlib import Path

import torch


PROJECT = Path("descriptor")
BUILDER = PROJECT / "scripts/build_table4_privileged_controls.py"
ROOT = PROJECT / "results/ga_nrl_five"
SUMMARY = PROJECT / "paper_outputs/tables/table_nrgd_geometry_sketch.csv"
FIELDS = ("allocation_mse", "allocation_mse_std", "capacity_mse", "capacity_mse_std",
          "fraction_nmse", "fraction_nmse_std")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--systems", default="all",
                        help="Comma-separated benchmark IDs; 'all' preserves original ordering")
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("archived_table1_builder", BUILDER)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load archived Table 1 builder")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    original_systems = dict(module.SEEDS)
    systems = list(original_systems) if args.systems == "all" else args.systems.split(",")
    if any(system not in original_systems for system in systems):
        raise ValueError(f"unknown benchmark in {systems}")
    if systems != list(original_systems) and systems != ["synthetic"]:
        raise ValueError("partial replay only supports Synthetic; other subsets change the builder split index")
    module.SEEDS = {system: original_systems[system] for system in systems}
    torch.set_num_threads(1)
    captured = []
    original_row = module._row
    original_index = {system: index for index, system in enumerate(original_systems)}
    source_hashes = {"builder_sha256": sha(BUILDER),
                     "baseline_comparison_sha256": sha(ROOT / "baseline_comparison.csv"),
                     "training_code_sha256": sha(PROJECT / "src/implicit_surrogate/ga_nrl/training.py")}
    asset_hashes = {system: {"target_sha256": sha(ROOT / "artifacts" / f"{system}_allocation_target.npz"),
                             "local_geometry_sha256": sha(ROOT / "matched_probe_geometry" / system / "local_geometry.npz")}
                    for system in systems}

    def capture_row(benchmark: str, input_class: str, label: str, values: list[dict]):
        if len(values) != 3:
            raise ValueError(f"expected three router seeds: {benchmark} {input_class} {label}")
        for seed, metrics in zip(module.ROUTER_SEEDS, values):
            refit = input_class == "Privileged geometry sketch" or label == "NRGD"
            captured.append({"benchmark": benchmark, "input_class": input_class,
                             "method": label, "router_seed": seed,
                             "split_seed": 17000 + original_systems[benchmark] + original_index[benchmark],
                             "allocation_mse": metrics["allocation_mse"],
                             "capacity_mse": metrics["capacity_mse"],
                             "fraction_nmse": metrics["fraction_nmse"],
                             "capacity_r2": metrics["capacity_r2"],
                             "fraction_mean_correlation": metrics["fraction_mean_correlation"],
                             "evidence": ("REFIT_CURRENT_ENVIRONMENT" if refit else
                                          "REUSED_ARCHIVED_PER_SEED_BASELINE_CSV")})
        print(f"completed {benchmark}/{input_class}/{label}", flush=True)
        return original_row(benchmark, input_class, label, values)

    module._row = capture_row
    summary_path = out / "table1_refit_summary.csv"
    start = time.perf_counter()
    exit_code = module.main(str(ROOT), str(summary_path))
    elapsed = time.perf_counter() - start
    if exit_code != 0:
        raise RuntimeError(f"archived builder exited with {exit_code}")
    rows = read_csv(summary_path)
    archived = {(r["benchmark"], r["input_class"], r["input"]): r for r in read_csv(SUMMARY)}
    checks = []
    for row in rows:
        key = (row["benchmark"], row["input_class"], row["input"])
        previous = archived[key]
        differences = {field: abs(float(row[field]) - float(previous[field])) for field in FIELDS}
        checks.append({"benchmark": row["benchmark"], "input_class": row["input_class"],
                       "method": row["input"], "max_abs_difference": max(differences.values()),
                       "all_fields_match_1e_minus_8": all(value <= 1e-8 for value in differences.values()),
                       "archived_summary_sha256": sha(SUMMARY),
                       "refit_summary_sha256": sha(summary_path)})
    write_csv(out / "table1_refit_seed_rows.csv", captured)
    write_csv(out / "table1_refit_check.csv", checks)
    report = {"systems": systems, "summary_rows": len(rows), "captured_seed_rows": len(captured),
              "refitted_seed_rows": sum(r["evidence"] == "REFIT_CURRENT_ENVIRONMENT" for r in captured),
              "reused_baseline_seed_rows": sum(r["evidence"] == "REUSED_ARCHIVED_PER_SEED_BASELINE_CSV" for r in captured),
              "elapsed_seconds": elapsed, "maximum_summary_difference": max(r["max_abs_difference"] for r in checks),
              "summary_match_1e_minus_8": all(r["all_fields_match_1e_minus_8"] for r in checks),
              "summary_match_1e_minus_6": all(r["max_abs_difference"] <= 1e-6 for r in checks),
              "source_hashes": source_hashes, "asset_hashes": asset_hashes,
              "output_root": str(out)}
    (out / "table1_refit_status.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("systems", "summary_rows", "captured_seed_rows",
                                                 "elapsed_seconds", "maximum_summary_difference",
                                                 "summary_match_1e_minus_8")}, indent=2))


if __name__ == "__main__":
    main()
