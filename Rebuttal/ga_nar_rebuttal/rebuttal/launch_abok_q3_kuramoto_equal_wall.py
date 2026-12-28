"""Launch the locked three-seed Kuramoto original-budget label comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(workspace: Path, root: Path, config_path: Path, devices: list[str],
        execute: bool) -> dict:
    workspace, root, config_path = (path.resolve() for path in
                                    (workspace, root, config_path))
    config = json.loads(config_path.read_text())
    quality_path = root / config["label_quality"]
    labels_path = root / config["labels"]
    pilot_path = root / config["cost_pilot"]
    if not labels_path.exists() or not quality_path.exists():
        raise FileNotFoundError("Locked Kuramoto label pool is incomplete")
    quality = json.loads(quality_path.read_text())
    pilot = json.loads(pilot_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_KURAMOTO_EQUAL_WALL_V1" or
            config["train_seeds"] != [0, 1, 2] or
            config["label_count"] != 3650000 or
            config["geometry_epochs_max"] != 200 or config["label_epochs_max"] != 1 or
            config["test_used_for_selection"] or config["paper_faithful_result"] or
            quality["status"] != "PASS_KURAMOTO_EQUAL_WALL_LABELS_PHYSICAL_AND_DISJOINT" or
            quality["source_sha256"]["labels"] != sha(labels_path) or
            quality["source_sha256"]["pilot"] != sha(pilot_path) or
            pilot["geometry_status"] != "resolved" or
            not pilot["center_match_archived"]):
        raise ValueError("Kuramoto equal-wall training lock differs")
    jobs = [(variant, seed) for variant in
            (config["geometry_variant"], config["label_variant"])
            for seed in config["train_seeds"]]
    output = root / "rebuttal_runs/ABOK_Q3_KURAMOTO_EQUAL_WALL_V1"
    if not execute:
        return {"status": "DRY_RUN", "jobs": jobs, "devices": devices,
                "label_generation_sec": quality["generation_wall_sec"],
                "geometry_construction_sec": pilot["geometry_construction_wall_sec"]}

    def queue(device: str, assigned: list[tuple[str, int]]) -> list[dict]:
        rows = []
        env = os.environ.copy()
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONPATH"] = os.pathsep.join(
            (str(workspace), str(root), str(workspace / config["source_release"])))
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            env[key] = "1"
        for variant, seed in assigned:
            folder = output / "runs/kuramoto64" / variant / str(seed)
            metrics_path = folder / "metrics.json"
            if metrics_path.exists():
                metrics = json.loads(metrics_path.read_text())
                if (metrics["protocol"] != config["protocol_id"] or
                        metrics["extra_labels_sha256"] != sha(labels_path) or
                        metrics["label_quality_audit_sha256"] != sha(quality_path)):
                    raise ValueError(f"Existing Kuramoto run differs: {variant}/{seed}")
                row = {"variant": variant, "seed": seed, "status": "REUSED",
                       "metrics_sha256": sha(metrics_path)}
            else:
                epochs = (config["geometry_epochs_max"] if variant == config["geometry_variant"]
                          else config["label_epochs_max"])
                command = [sys.executable, "-m", "rebuttal.run_e05_equal_budget_exploratory",
                           "--workspace", str(workspace), "--out", str(output / "runs"),
                           "--system", "kuramoto64", "--variant", variant,
                           "--seed", str(seed), "--epochs", str(epochs),
                           "--device", device, "--extra-labels", str(labels_path),
                           "--label-quality-audit", str(quality_path),
                           "--protocol-id", config["protocol_id"]]
                completed = subprocess.run(command, cwd=workspace, env=env,
                                           capture_output=True, text=True)
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "launcher.log").write_text(completed.stdout + "\n" + completed.stderr)
                row = {"variant": variant, "seed": seed,
                       "status": "COMPLETED" if completed.returncode == 0 and metrics_path.exists() else "FAILED",
                       "returncode": completed.returncode,
                       "log": str(folder / "launcher.log")}
                if metrics_path.exists():
                    row["metrics_sha256"] = sha(metrics_path)
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(queue, device, jobs[i::len(devices)])
                   for i, device in enumerate(devices)]
        rows = [row for future in as_completed(futures) for row in future.result()]
    rows.sort(key=lambda row: (row["variant"], row["seed"]))
    failures = [row for row in rows if row["status"] == "FAILED"]
    summary = {"status": "COMPLETE" if not failures else "PARTIAL_FAILURE",
               "protocol_id": config["protocol_id"], "jobs": 6,
               "results": rows, "failures": failures,
               "test_used_for_selection": False,
               "source_sha256": {"config": sha(config_path), "pilot": sha(pilot_path),
                                 "labels": sha(labels_path), "quality": sha(quality_path),
                                 "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        raise RuntimeError(f"Kuramoto comparison has failures: {failures}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:0,cuda:1")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    result = run(args.workspace, args.root, args.config,
                 args.devices.split(","), args.execute)
    print(json.dumps({"status": result["status"], "jobs": result["jobs"],
                      "failures": result.get("failures", [])}, indent=2))


if __name__ == "__main__":
    main()
