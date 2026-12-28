"""Run nine IEEE/ReLU main-style legacy jobs on v2 response-derived targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np


EXPERIMENT = "ABOK_Q2_IEEE_MAINSTYLE_V1"
SYSTEM = "ieee118_acpf"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def target_source(workspace: Path, bank: int) -> tuple[Path, dict]:
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    target_dir = root / "rebuttal_runs/ABOK_Q2_IEEE_MAINSTYLE_TARGETS_V1" / SYSTEM / str(bank)
    target = target_dir / "targets.npz"
    manifest = json.loads((target_dir / "manifest.json").read_text())
    original = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / SYSTEM / "dataset.npz"
    v2 = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    response = root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP" / SYSTEM / str(bank) / "response_bank.npz"
    checks = manifest["source_sha256"]
    if (checks["model_dataset"] != sha(original) or checks["geometry_dataset"] != sha(v2) or
            checks["response_bank"] != sha(response) or checks["targets"] != sha(target) or
            not manifest["train_only"] or manifest["test_used"] or
            manifest["bank_seed"] != bank or manifest["geometry_output_dimension"] != 180 or
            manifest["model_output_dimension"] != 181):
        raise ValueError(f"IEEE target provenance failed: {bank}")
    with np.load(target, allow_pickle=False) as arrays, np.load(original, allow_pickle=False) as data:
        indices = arrays["center_indices"].astype(int)
        p, rho, pi = arrays["projector"], arrays["rho"], arrays["pi"]
        if (len(indices) != 1024 or not np.isin(indices, data["train"]).all() or
                np.intersect1d(indices, data["val"]).size or
                np.intersect1d(indices, data["test"]).size or
                not np.array_equal(arrays["centers"], data["q"][indices]) or
                rho.shape != (1024,) or pi.shape != (1024, 2) or
                not np.isfinite(rho).all() or not np.isfinite(pi).all() or
                not np.allclose(pi.sum(axis=1), 1, atol=1e-12) or
                not np.allclose(p, p.T, atol=1e-10) or
                not np.allclose(p @ p, p, atol=1e-8)):
            raise ValueError(f"IEEE target arrays failed: {bank}")
    return target, manifest


def one_job(workspace: Path, out: Path, config: dict, bank: int, seed: int,
            device: str, target: Path, target_manifest: dict) -> dict:
    run_root = out / EXPERIMENT / str(bank) / str(seed)
    metrics = run_root / "results" / SYSTEM / "ganar_relu" / str(seed) / "metrics.json"
    if metrics.exists():
        row = json.loads(metrics.read_text())
        if row["data_manifest"].get("abok_target_sha256") != sha(target):
            raise ValueError(f"Existing metrics have a different target: {metrics}")
        return {"bank_seed": bank, "train_seed": seed, "status": "REUSED",
                "mse_std": row["mse_std"], "best_val": row["best_val"],
                "best_epoch": row["best_epoch"], "metrics_sha256": sha(metrics)}
    run_root.mkdir(parents=True, exist_ok=True)
    release = workspace / config["source_release"]
    code = f"""
import dataclasses
import numpy as np
import torch
from pathlib import Path
import ganar_lw_independent.run_one as runner
release = Path({str(release)!r})
target = Path({str(target)!r})
base = runner.load_independent_dataset({SYSTEM!r}, release)
with np.load(target, allow_pickle=False) as arrays, np.load(release / 'data_store/processed' / {SYSTEM!r} / 'dataset.npz', allow_pickle=False) as raw:
    geometry_x = (arrays['centers'] - raw['q_mean']) / raw['q_scale']
    updated = dataclasses.replace(base, geometry_x=geometry_x,
        rho=arrays['rho'], pi=arrays['pi'], projector=arrays['projector'],
        manifest={{**base.manifest, 'geometry': 'ABOK_Q2_IEEE_MAINSTYLE_V1',
                  'abok_bank_seed': {bank}, 'abok_target_sha256': {sha(target)!r},
                  'abok_response_bank_sha256': {target_manifest['source_sha256']['response_bank']!r},
                  'abok_geometry_dataset_sha256': {target_manifest['source_sha256']['geometry_dataset']!r},
                  'sizes': {{**base.manifest['sizes'], 'geometry': len(geometry_x)}}}})
runner.load_independent_dataset = lambda name, root: updated
torch.manual_seed({20261109 + seed})
runner.run({SYSTEM!r}, 'ganar_relu', {seed},
    epochs={config['epochs']}, lambda_rho={config['rho_loss_weight']},
    lambda_pi={config['pi_loss_weight']}, root=str(release), device={device!r},
    physics_weight={config['physics_weight']}, output_root={str(run_root)!r},
    gamma_init={config['gamma_init']}, anchor_features={config['anchor_features']},
    ridge_adapter={config['ridge_adapter']})
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(release)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[key] = "1"
    completed = subprocess.run([sys.executable, "-c", code], cwd=workspace,
                               env=env, text=True, capture_output=True)
    (run_root / "launcher.log").write_text(completed.stdout + "\n" + completed.stderr)
    if completed.returncode or not metrics.exists():
        return {"bank_seed": bank, "train_seed": seed, "status": "FAILED",
                "returncode": completed.returncode, "log": str(run_root / "launcher.log")}
    row = json.loads(metrics.read_text())
    return {"bank_seed": bank, "train_seed": seed, "status": "COMPLETED_EXPLORATORY",
            "mse_std": row["mse_std"], "best_val": row["best_val"],
            "best_epoch": row["best_epoch"], "metrics_sha256": sha(metrics)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:1,cuda:5")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    workspace, config_path, out = (path.resolve() for path in
                                   (args.workspace, args.config, args.out))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q2_IEEE_MAINSTYLE_BANK_TARGETS_V1" or
            config["bank_seeds"] != [101, 202, 303] or
            config["train_seeds"] != [0, 1, 2] or
            config["rho_loss_weight"] != .5 or config["pi_loss_weight"] != .5 or
            config["paper_faithful_result"] or config["test_used_for_model_selection"]):
        raise ValueError("IEEE main-style training protocol changed")
    devices = [device.strip() for device in args.devices.split(",") if device.strip()]
    if not devices:
        raise ValueError("At least one device is required")
    targets = {bank: target_source(workspace, bank) for bank in config["bank_seeds"]}
    jobs = [(bank, seed) for bank in config["bank_seeds"] for seed in config["train_seeds"]]
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "jobs": jobs, "devices": devices,
                          "target_sha256": {str(bank): sha(path) for bank, (path, _) in targets.items()},
                          "out": str(out / EXPERIMENT)}, indent=2))
        return

    def device_queue(device: str, assigned: list[tuple[int, int]]) -> list[dict]:
        rows = []
        for bank, seed in assigned:
            target, manifest = targets[bank]
            row = one_job(workspace, out, config, bank, seed, device, target, manifest)
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
        return rows

    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(device_queue, device, jobs[i::len(devices)])
                   for i, device in enumerate(devices)]
        results = [row for future in as_completed(futures) for row in future.result()]
    results.sort(key=lambda row: (row["bank_seed"], row["train_seed"]))
    failures = [row for row in results if row["status"] == "FAILED"]
    summary = {"status": "EXPLORATORY_COMPLETE" if not failures else "PARTIAL_FAILURE",
               "experiment": EXPERIMENT, "jobs": len(jobs), "results": results,
               "config_sha256": sha(config_path), "target_bank_sha256":
               {str(bank): sha(path) for bank, (path, _) in targets.items()},
               "test_used_for_selection": False, "paper_faithful_result": False,
               "failures": failures}
    summary_path = out / EXPERIMENT / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
