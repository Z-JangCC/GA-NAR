"""Run legacy anchor-only LayerwiseGANAR across E04-R projectors."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator


EXPERIMENT = "ABOK_E04R_LEGACY_PATH_V1"
STATUS = "EXPLORATORY_LEGACY_ANCHOR_PATH_NOT_PAPER_FAITHFUL"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bank_projector(bank_dir: Path) -> tuple[np.ndarray, int]:
    with np.load(bank_dir / "response_bank.npz", allow_pickle=False) as saved:
        scores, directions, valid = (saved[name] for name in
                                     ("scores", "directions", "valid"))
    if not valid.all() or not np.isfinite(scores).all():
        raise ValueError(f"invalid response bank: {bank_dir}")
    moment = np.einsum("nk,nki,nkj->ij", scores[:, 0], directions, directions) / len(scores)
    projected, _, _ = project_response_operator(moment)
    p, rank, _ = extract_dominant_response_subspace(projected)
    return np.asarray(p, dtype=np.float64), rank


def execute_one(workspace: Path, config: dict, job: dict, device: str,
                out: Path) -> dict:
    system, bank, seed = job["system"], job["bank_seed"], job["train_seed"]
    run_root = out / EXPERIMENT / system / str(bank) / str(seed)
    model_name = f"ganar_{config['activation'][system]}"
    metrics = run_root / "results" / system / model_name / str(seed) / "metrics.json"
    if metrics.exists():
        return {"system": system, "bank_seed": bank, "train_seed": seed,
                "status": "REUSED", "metrics": str(metrics)}
    bank_root = workspace / "Rebuttal/ga_nar_rebuttal/rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP"
    p, rank = bank_projector(bank_root / system / str(bank))
    projector_path = run_root / "projector.npy"
    run_root.mkdir(parents=True, exist_ok=True)
    np.save(projector_path, p)
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    code = f"""
import dataclasses
import numpy as np
from pathlib import Path
import ganar_lw_independent.run_one as runner
base = runner.load_independent_dataset({system!r}, Path({str(release)!r}))
p = np.load(Path({str(projector_path)!r}), allow_pickle=False)
runner.load_independent_dataset = lambda name, root: dataclasses.replace(base, projector=p)
runner.run({system!r}, {model_name!r}, {seed}, epochs={config['epochs']},
           lambda_rho=0.0, lambda_pi=0.0, root={str(release)!r},
           device={device!r}, physics_weight=0.0,
           output_root={str(run_root)!r}, gamma_init=-8.0,
           anchor_features=False, ridge_adapter=True)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(release)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"; env["MKL_NUM_THREADS"] = "1"; env["OPENBLAS_NUM_THREADS"] = "1"
    completed = subprocess.run([sys.executable, "-c", code], cwd=workspace,
                               env=env, text=True, capture_output=True)
    (run_root / "launcher.log").write_text(completed.stdout + "\n" + completed.stderr)
    if completed.returncode != 0 or not metrics.exists():
        return {"system": system, "bank_seed": bank, "train_seed": seed,
                "status": "FAILED", "returncode": completed.returncode,
                "rank": rank, "log": str(run_root / "launcher.log")}
    saved = json.loads(metrics.read_text())
    return {"system": system, "bank_seed": bank, "train_seed": seed,
            "status": STATUS, "rank": rank, "mse_std": saved["mse_std"],
            "best_val": saved["best_val"], "metrics": str(metrics),
            "metrics_sha256": sha(metrics)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    workspace, config_path, out = (path.resolve() for path in
                                   (args.workspace, args.config, args.out))
    config = json.loads(config_path.read_text())
    jobs = [{"system": system, "bank_seed": bank, "train_seed": seed}
            for system in config["systems"] for bank in config["bank_seeds"]
            for seed in config["train_seeds"]]
    devices = [x.strip() for x in args.devices.split(",") if x.strip()]
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "experiment": EXPERIMENT,
                          "jobs": len(jobs), "devices": devices,
                          "output": str(out / EXPERIMENT)}, indent=2))
        return
    results = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(devices))) as pool:
        futures = {pool.submit(execute_one, workspace, config, job,
                               devices[i % len(devices)], out): job
                   for i, job in enumerate(jobs)}
        for future in as_completed(futures):
            result = future.result(); results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    results.sort(key=lambda x: (x["system"], x["bank_seed"], x["train_seed"]))
    failures = [x for x in results if x["status"] == "FAILED"]
    summary = {"status": STATUS if not failures else "PARTIAL_FAILURE",
               "experiment": EXPERIMENT, "jobs": len(jobs),
               "completed": len(results) - len(failures), "failures": failures,
               "results": results, "config_sha256": sha(config_path),
               "test_used_for_selection": False, "paper_faithful_result": False}
    summary_path = out / EXPERIMENT / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
