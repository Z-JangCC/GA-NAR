"""Run the E04-R exploratory bank x train-seed MSE matrix on multiple GPUs."""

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

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
BANK_SEEDS = (101, 202, 303)
TRAIN_SEEDS = (0, 1, 2)
EXPERIMENT = "E04_R_EXPLORATORY_MSE"
GATE_STATUS = "E04_R_EXPLORATORY_GATE_FAILED_NOT_PAPER_CLAIM"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bank_projector(bank_dir: Path) -> tuple[np.ndarray, int]:
    with np.load(bank_dir / "response_bank.npz", allow_pickle=False) as data:
        scores, directions, valid = data["scores"], data["directions"], data["valid"]
    if not valid.all() or not np.isfinite(scores).all():
        raise ValueError(f"invalid response bank: {bank_dir}")
    moment = np.einsum("nk,nki,nkj->ij", scores[:, 0], directions, directions) / len(scores)
    projected, _, _ = project_response_operator(moment)
    projector, rank, _ = extract_dominant_response_subspace(projected)
    return np.asarray(projector, dtype=np.float64), int(rank)


def run_one(job: tuple[str, int, int], workspace: Path, out_root: Path,
            bank_root: Path, epochs: int, device: str) -> dict:
    system, bank_seed, train_seed = job
    target = out_root / EXPERIMENT / system / str(bank_seed) / str(train_seed)
    metrics = target / "metrics.json"
    if metrics.exists():
        return {"system": system, "bank_seed": bank_seed, "train_seed": train_seed,
                "status": "REUSED_EXISTING_ARTIFACT", "metrics": str(metrics)}
    projector, rank = bank_projector(bank_root / system / str(bank_seed))
    target.mkdir(parents=True, exist_ok=True)
    projector_path = target / "projector.npy"
    np.save(projector_path, projector)
    code = f"""
import json
import numpy as np
from pathlib import Path
from rebuttal.run_exploratory_e03 import train_one
projector = np.load(Path({str(projector_path)!r}), allow_pickle=False)
train_one(Path({str(workspace)!r}), Path({str(out_root)!r}), {system!r},
          'relu' if {system!r} != 'nonlinear_heat_fem' else 'softplus',
          'physics_true', {train_seed}, {epochs}, 256, {device!r},
          projector_override=projector,
          experiment_id={EXPERIMENT!r}, gate_status={GATE_STATUS!r},
          run_relative=Path({system!r}) / {str(bank_seed)!r} / {str(train_seed)!r})
"""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = (str(workspace / "Rebuttal/ga_nar_rebuttal") + ":" +
                                  str(workspace / "ganar_reproducibility_previous_public14/src"))
    completed = subprocess.run([sys.executable, "-c", code], cwd=workspace,
                               env=environment, text=True, capture_output=True)
    log = target / "launcher.log"
    log.write_text(completed.stdout + "\n--- stderr ---\n" + completed.stderr)
    if completed.returncode != 0 or not metrics.exists():
        return {"system": system, "bank_seed": bank_seed, "train_seed": train_seed,
                "status": "FAILED", "returncode": completed.returncode,
                "rank": rank, "log": str(log)}
    return {"system": system, "bank_seed": bank_seed, "train_seed": train_seed,
            "status": GATE_STATUS, "rank": rank, "metrics": str(metrics),
            "log": str(log)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--bank-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=400)
    args = parser.parse_args()
    workspace, bank_root, out_root = (path.resolve() for path in
                                      (args.workspace, args.bank_root, args.out))
    gpus = [int(value) for value in args.gpus.split(",") if value.strip()]
    jobs = [(system, bank_seed, train_seed) for system in SYSTEMS
            for bank_seed in BANK_SEEDS for train_seed in TRAIN_SEEDS]
    assignments = [(job, f"cuda:{gpus[index % len(gpus)]}") for index, job in enumerate(jobs)]
    out_root.mkdir(parents=True, exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(assignments))) as pool:
        futures = {pool.submit(run_one, job, workspace, out_root, bank_root,
                               args.epochs, device): (job, device)
                   for job, device in assignments}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    results.sort(key=lambda row: (row["system"], row["bank_seed"], row["train_seed"]))
    failed = [row for row in results if row["status"] == "FAILED"]
    summary = {"status": GATE_STATUS if not failed else "E04_R_EXPLORATORY_PARTIAL_FAILURE",
               "experiment_id": EXPERIMENT, "jobs": len(results),
               "systems": list(SYSTEMS), "bank_seeds": list(BANK_SEEDS),
               "train_seeds": list(TRAIN_SEEDS), "completed": len(results) - len(failed),
               "failed": len(failed), "epochs": args.epochs,
               "test_used_for_selection": False, "scientific_performance_result": False,
               "model_level_mse_result": False if failed else True,
               "claim_boundary": "Exploratory candidate-model MSE across independently prepared response-bank projectors; G1/G2/Appendix J are not certified and no paper claim is permitted.",
               "results": results}
    path = out_root / EXPERIMENT / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in
                      ("status", "jobs", "completed", "failed", "bank_seeds", "train_seeds")}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
