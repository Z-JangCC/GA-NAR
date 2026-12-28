"""Launch six locked no-geometry capacity controls on wall-near label pools."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


EXPERIMENT = "ABOK_Q3_WALL_NEAR_CAPACITY_V1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_inputs(workspace: Path, config: dict, selected: list[str]) -> dict:
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    sources = {}
    for system in selected:
        spec = config["systems"][system]
        dataset = release / "data_store/processed" / system / "dataset.npz"
        labels = root / spec["labels"]
        summary_path = root / spec["label_summary"]
        cost_path = root / spec["geometry_cost"]
        summary = json.loads(summary_path.read_text())
        cost = json.loads(cost_path.read_text())
        with np.load(dataset, allow_pickle=False) as data, np.load(labels, allow_pickle=False) as extra:
            if (len(extra["q"]) != spec["label_count"] or
                    len(extra["z"]) != spec["label_count"] or
                    extra["q"].shape[1:] != data["q"].shape[1:] or
                    extra["z"].shape[1:] != data["z"].shape[1:] or
                    not np.isfinite(extra["q"]).all() or
                    not np.isfinite(extra["z"]).all()):
                raise ValueError(f"Invalid wall-near label dimensions: {system}")
        if system == "ieee118_acpf":
            quality_path = root / spec["label_quality"]
            quality = json.loads(quality_path.read_text())
            v2_dataset = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
            with np.load(dataset, allow_pickle=False) as original, np.load(v2_dataset, allow_pickle=False) as v2:
                for key in ("q", "train", "val", "test", "q_mean", "q_scale"):
                    if not np.array_equal(original[key], v2[key]):
                        raise ValueError(f"IEEE v2 differs from original in {key}")
            if (quality["status"] != "E05_IEEE_V2_REAL_LABELS_QUALITY_VERIFIED" or
                    quality["source_hashes"]["labels"] != sha(labels) or
                    quality["source_hashes"]["original_dataset"] != sha(v2_dataset) or
                    quality["duplicate_extra_inputs"] or any(quality["split_overlaps"].values()) or
                    quality["test_used_for_selection"] or
                    summary["labels_sha256"] != sha(labels) or
                    summary["label_count"] != spec["label_count"] or
                    cost["status"] != "PASS_FULL_FRESH_IEEE_V2_GEOMETRY_COST"):
                raise ValueError("IEEE wall-near labels or cost are not certified")
            quality_hash = sha(quality_path)
            label_wall, geometry_wall = summary["label_wall_sec"], cost["full_wall_sec"]
        else:
            if (summary["status"] != "PASS_HEAT_WALL_NEAR_LABELS_PHYSICS_AND_SPLITS" or
                    summary["source_sha256"]["labels"] != sha(labels) or
                    any(summary["split_and_pool_overlaps"].values()) or
                    summary["max_physical_residual"] > 1e-8 or
                    summary["test_used_for_selection"] or
                    cost["status"] != "E05_HEAT_FRESH_GEOMETRY_COST_V2_MEASURED"):
                raise ValueError("Heat wall-near labels or cost are not certified")
            quality_path, quality_hash = summary_path, sha(summary_path)
            label_wall, geometry_wall = summary["label_wall_sec"], cost["fresh_geometry_wall_sec"]
        sources[system] = {"labels": labels, "labels_sha256": sha(labels),
                           "label_quality": quality_path, "label_quality_sha256": quality_hash,
                           "dataset_sha256": sha(dataset), "cost_sha256": sha(cost_path),
                           "label_wall_sec": label_wall, "geometry_wall_sec": geometry_wall}
    return sources


def run_one(workspace: Path, root: Path, config: dict, sources: dict,
            system: str, seed: int, device: str) -> dict:
    folder = root / EXPERIMENT / system / config["variant"] / str(seed)
    metrics_path = folder / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        if (metrics["extra_labels_sha256"] != sources[system]["labels_sha256"] or
                metrics["label_quality_audit_sha256"] != sources[system]["label_quality_sha256"]):
            raise ValueError(f"Existing wall-near run has different inputs: {system}/{seed}")
        return {"system": system, "seed": seed, "status": "REUSED",
                "mse_std": metrics["standardized_test_mse"],
                "physical_residual_mean": metrics["physical_residual_mean"],
                "metrics_sha256": sha(metrics_path)}
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    command = [sys.executable, "-m", "rebuttal.run_e05_equal_budget_exploratory",
               "--workspace", str(workspace), "--out", str(root / EXPERIMENT),
               "--system", system, "--variant", config["variant"],
               "--seed", str(seed), "--epochs", str(config["epochs"]),
               "--device", device, "--extra-labels", str(sources[system]["labels"]),
               "--label-quality-audit", str(sources[system]["label_quality"]),
               "--protocol-id", config["protocol_id"]]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(release), str(workspace),
                                       str(workspace / "Rebuttal/ga_nar_rebuttal")))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "1"
    completed = subprocess.run(command, cwd=workspace, env=env,
                               capture_output=True, text=True)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "launcher.log").write_text(completed.stdout + "\n" + completed.stderr)
    if completed.returncode or not metrics_path.exists():
        return {"system": system, "seed": seed, "status": "FAILED",
                "returncode": completed.returncode, "log": str(folder / "launcher.log")}
    metrics = json.loads(metrics_path.read_text())
    return {"system": system, "seed": seed, "status": "COMPLETED_EXPLORATORY",
            "mse_std": metrics["standardized_test_mse"],
            "physical_residual_mean": metrics["physical_residual_mean"],
            "metrics_sha256": sha(metrics_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--systems", default="all")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    workspace, config_path, out = (path.resolve() for path in
                                   (args.workspace, args.config, args.out))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != EXPERIMENT or
            sorted(config["systems"]) != ["ieee118_acpf", "nonlinear_heat_fem"] or
            config["train_seeds"] != [0, 1, 2] or config["epochs"] != 200 or
            config["variant"] != "capacity_warm_nplus" or
            config["test_used_for_selection"] or config["paper_faithful_result"]):
        raise ValueError("Wall-near capacity protocol changed")
    selected = (list(config["systems"]) if args.systems == "all" else
                [system.strip() for system in args.systems.split(",")])
    if not selected or len(set(selected)) != len(selected) or any(
            system not in config["systems"] for system in selected):
        raise ValueError("Invalid system selection")
    sources = check_inputs(workspace, config, selected)
    jobs = [(system, seed) for system in selected for seed in config["train_seeds"]]
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "jobs": jobs, "device": args.device,
                          "cost_ratio": {system: row["label_wall_sec"] / row["geometry_wall_sec"]
                                         for system, row in sources.items()}}, indent=2))
        return
    results = []
    for system, seed in jobs:
        row = run_one(workspace, out, config, sources, system, seed, args.device)
        results.append(row)
        print(json.dumps(row, sort_keys=True), flush=True)
    failures = [row for row in results if row["status"] == "FAILED"]
    summary = {"status": "EXPLORATORY_COMPLETE" if not failures else "PARTIAL_FAILURE",
               "protocol_id": EXPERIMENT, "jobs": len(jobs), "results": results,
               "failures": failures, "config_sha256": sha(config_path),
               "sources": {system: {key: value if not isinstance(value, Path) else str(value)
                                    for key, value in row.items()} for system, row in sources.items()},
               "test_used_for_selection": False, "paper_faithful_result": False}
    path = out / EXPERIMENT / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
