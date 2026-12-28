"""Launch the full matched active-path Heat attribution matrix."""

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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def one_job(workspace: Path, root: Path, output: Path, lock: dict,
            bank: int, variant: str, seed: int, device: str) -> dict:
    target_path = root / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1" / str(bank) / variant / "targets.npz"
    protocol = f"ABOK_Q2_HEAT_ATTRIBUTION_{variant.upper()}_BANK{bank}_V1"
    config = {key: lock[key] for key in (
        "source_release", "geometry_centers", "train_seeds", "epochs", "patience",
        "batch_size", "geometry_batch_size", "learning_rate", "weight_decay",
        "adapter_scale", "learnable_layer_scale", "freeze_warm_backbone",
        "rho_loss_weight", "pi_loss_weight", "physics_weight", "hidden_dim",
        "ff_width", "layers", "selection_metric", "test_used_for_selection")}
    config.update({"protocol_id": protocol,
                   "target_bank": str(target_path.relative_to(root)),
                   "variant": variant, "bank_seed": bank,
                   "paper_faithful_result": False,
                   "geometry_gate_certified": False,
                   "scope": lock["scope"]})
    config_path = output / "configs" / str(bank) / f"{variant}.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(config, indent=2) + "\n"
    if config_path.exists() and config_path.read_text() != serialized:
        raise ValueError(f"Existing attribution job config differs: {config_path}")
    if not config_path.exists():
        config_path.write_text(serialized)
    run_dir = output / "runs" / str(bank) / variant / str(seed)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        if (metrics["config_sha256"] != sha(config_path) or
                metrics["target_sha256"] != sha(target_path)):
            raise ValueError(f"Existing run differs: {bank}/{variant}/{seed}")
        return {"bank_seed": bank, "variant": variant, "train_seed": seed,
                "status": "REUSED", "best_epoch": metrics["best_epoch"],
                "metrics_sha256": sha(metrics_path)}
    release = workspace / lock["source_release"]
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(release), str(workspace), str(root)))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[key] = "1"
    command = [sys.executable, str(root / "rebuttal/run_abok_q2_heat_paperfaithful_layerwise.py"),
               "--workspace", str(workspace), "--config", str(config_path),
               "--out", str(run_dir.parent), "--seed", str(seed), "--device", device]
    result = subprocess.run(command, cwd=workspace, env=env, text=True,
                            capture_output=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "launcher.log").write_text(result.stdout + "\n" + result.stderr)
    if result.returncode or not metrics_path.exists():
        return {"bank_seed": bank, "variant": variant, "train_seed": seed,
                "status": "FAILED", "returncode": result.returncode,
                "log": str(run_dir / "launcher.log")}
    metrics = json.loads(metrics_path.read_text())
    return {"bank_seed": bank, "variant": variant, "train_seed": seed,
            "status": "COMPLETED", "best_epoch": metrics["best_epoch"],
            "metrics_sha256": sha(metrics_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:1,cuda:5")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    workspace, config_path, output = (path.resolve() for path in
                                      (args.workspace, args.config, args.out))
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    lock = json.loads(config_path.read_text())
    targets_summary_path = root / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1/summary.json"
    targets = json.loads(targets_summary_path.read_text())
    if (lock["protocol_id"] != "ABOK_Q2_HEAT_PHYSICAL_ATTRIBUTION_V1" or
            targets["status"] != "ABOK_Q2_ATTRIBUTION_TARGETS_COMPLETE" or
            targets["source_sha256"]["config"] != sha(config_path) or
            len(targets["records"]) != 9 or lock["test_used_for_selection"]):
        raise ValueError("Attribution target lock is incomplete")
    jobs = [(bank, variant, seed) for bank in lock["bank_seeds"]
            for variant in lock["variants"] for seed in lock["train_seeds"]]
    devices = [device.strip() for device in args.devices.split(",") if device.strip()]
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "jobs": len(jobs),
                          "devices": devices, "targets_sha256": sha(targets_summary_path),
                          "output": str(output)}, indent=2))
        return
    def queue(device: str, assigned: list[tuple[int, str, int]]) -> list[dict]:
        rows = []
        for bank, variant, seed in assigned:
            row = one_job(workspace, root, output, lock, bank, variant, seed, device)
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
        return rows
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        groups = [(bank, variant) for bank in lock["bank_seeds"]
                  for variant in lock["variants"]]
        futures = [pool.submit(
            queue, device,
            [(bank, variant, seed) for bank, variant in groups[i::len(devices)]
             for seed in lock["train_seeds"]])
            for i, device in enumerate(devices)]
        results = [row for future in as_completed(futures) for row in future.result()]
    results.sort(key=lambda row: (row["bank_seed"], row["variant"], row["train_seed"]))
    failures = [row for row in results if row["status"] == "FAILED"]
    summary = {"status": "COMPLETE" if not failures else "PARTIAL_FAILURE",
               "protocol_id": lock["protocol_id"], "jobs": len(jobs),
               "results": results, "failures": failures,
               "test_used_for_selection": False,
               "source_sha256": {"config": sha(config_path),
                                 "targets": sha(targets_summary_path),
                                 "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
