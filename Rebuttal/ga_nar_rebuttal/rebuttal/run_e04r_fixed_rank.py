"""Fixed-archived-rank E04-R diagnostic on the existing independent banks."""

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

from ganar.nrgd.dominant_subspace import project_response_operator


EXPERIMENT = "ABOK_E04R_FIXED_RANK_V1"
STATUS = "EXPLORATORY_FIXED_RANK_GATE_FAILED_NOT_PAPER_CLAIM"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare(workspace: Path, config_path: Path) -> tuple[dict, list[dict]]:
    workspace = workspace.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_E04R_FIXED_ARCHIVED_RANK_EXPLORATORY_V1" or
            config["test_used_for_selection"] or config["paper_faithful_claim_allowed"] or
            config["bank_seeds"] != [101, 202, 303] or
            config["train_seeds"] != [0, 1, 2]):
        raise ValueError("fixed-rank diagnostic lock is invalid")
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    bank_root = root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP"
    jobs = []
    for system in config["systems"]:
        archive = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry" /
                   system / "geometry.json")
        archived_rank = int(json.loads(archive.read_text())["rank"])
        fixed_rank = int(config["fixed_rank"][system])
        if archived_rank != fixed_rank:
            raise ValueError(f"frozen rank differs from archived rank: {system}")
        for bank_seed in config["bank_seeds"]:
            bank_dir = bank_root / system / str(bank_seed)
            bank_path = bank_dir / "response_bank.npz"
            manifest = json.loads((bank_dir / "response_manifest.json").read_text())
            if sha(bank_path) != manifest["response_bank_sha256"]:
                raise ValueError(f"response-bank hash mismatch: {system}/{bank_seed}")
            with np.load(bank_path, allow_pickle=False) as saved:
                scores, directions, valid = (saved[name] for name in
                                             ("scores", "directions", "valid"))
            if not valid.all() or not np.isfinite(scores).all():
                raise ValueError(f"invalid response bank: {system}/{bank_seed}")
            moment = np.einsum("nk,nki,nkj->ij", scores[:, 0], directions, directions) / len(scores)
            projected, _, _ = project_response_operator(moment)
            eigenvalues, eigenvectors = np.linalg.eigh((projected + projected.T) / 2)
            basis = eigenvectors[:, -fixed_rank:]
            projector = basis @ basis.T
            if (fixed_rank >= len(projector) or
                    np.linalg.norm(projector @ projector - projector) > 1e-10 or
                    np.linalg.norm(projector - projector.T) > 1e-10 or
                    abs(np.trace(projector) - fixed_rank) > 1e-10):
                raise ValueError(f"invalid fixed-rank projector: {system}/{bank_seed}")
            for train_seed in config["train_seeds"]:
                jobs.append({"system": system, "bank_seed": bank_seed,
                             "train_seed": train_seed, "rank": fixed_rank,
                             "projector": projector, "bank_sha256": sha(bank_path),
                             "archive_sha256": sha(archive),
                             "activation": config["activation"][system]})
    if len(jobs) != 27:
        raise ValueError("fixed-rank matrix is incomplete")
    return config, jobs


def execute_one(workspace: Path, out: Path, config: dict, job: dict,
                device: str) -> dict:
    system, bank_seed, train_seed = (job[key] for key in
                                    ("system", "bank_seed", "train_seed"))
    run_dir = out / EXPERIMENT / system / str(bank_seed) / str(train_seed)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        if (metrics["experiment_id"] != EXPERIMENT or
                metrics["projector_sha256"] != hashlib.sha256(
                    np.ascontiguousarray(job["projector"]).view(np.uint8)).hexdigest()):
            raise ValueError(f"existing run differs from locked projector: {metrics_path}")
        return {"system": system, "bank_seed": bank_seed,
                "train_seed": train_seed, "status": "REUSED_VERIFIED_CONFIG"}
    run_dir.mkdir(parents=True, exist_ok=True)
    projector_path = run_dir / "projector.npy"
    np.save(projector_path, job["projector"])
    source_path = run_dir / "source_lock.json"
    source_path.write_text(json.dumps({
        "config_sha256": sha(out.parent / "configs/abok_e04r_fixed_rank_v1.json"),
        "response_bank_sha256": job["bank_sha256"],
        "rank_archive_sha256": job["archive_sha256"],
        "projector_sha256": sha(projector_path),
        "fixed_rank": job["rank"], "device": device,
    }, indent=2) + "\n")
    code = f"""
import numpy as np
from pathlib import Path
from rebuttal.run_exploratory_e03 import train_one
projector = np.load(Path({str(projector_path)!r}), allow_pickle=False)
train_one(Path({str(workspace)!r}), Path({str(out)!r}), {system!r},
          {job['activation']!r}, 'physics_true', {train_seed},
          {config['epochs']}, {config['batch_size']}, {device!r},
          projector_override=projector, experiment_id={EXPERIMENT!r},
          gate_status={STATUS!r},
          run_relative=Path({system!r}) / {str(bank_seed)!r} / {str(train_seed)!r},
          adapter_scale={config['adapter_scale']})
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = (str(workspace / "Rebuttal/ga_nar_rebuttal") + ":" +
                         str(workspace / "ganar_reproducibility_previous_public14/src"))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run([sys.executable, "-c", code], cwd=workspace,
                               env=env, text=True, capture_output=True)
    (run_dir / "launcher.log").write_text(completed.stdout + "\n" + completed.stderr)
    if completed.returncode != 0 or not metrics_path.exists():
        return {"system": system, "bank_seed": bank_seed,
                "train_seed": train_seed, "status": "FAILED",
                "returncode": completed.returncode}
    return {"system": system, "bank_seed": bank_seed,
            "train_seed": train_seed, "status": STATUS,
            "metrics_sha256": sha(metrics_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:1,cuda:7")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--only-system")
    parser.add_argument("--only-bank", type=int)
    args = parser.parse_args()
    workspace, config_path, out = (path.resolve() for path in
                                   (args.workspace, args.config, args.out))
    config, jobs = prepare(workspace, config_path)
    subset = args.only_system is not None or args.only_bank is not None
    if args.only_system is not None:
        jobs = [job for job in jobs if job["system"] == args.only_system]
    if args.only_bank is not None:
        jobs = [job for job in jobs if job["bank_seed"] == args.only_bank]
    if not jobs:
        raise ValueError("requested fixed-rank subset is empty")
    devices = [value.strip() for value in args.devices.split(",") if value.strip()]
    if not devices or args.workers < 1:
        raise ValueError("at least one device and worker are required")
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "experiment": EXPERIMENT,
                          "jobs": len(jobs), "config_sha256": sha(config_path),
                          "ranks": config["fixed_rank"], "devices": devices,
                          "output": str(out / EXPERIMENT)}, indent=2))
        return
    results = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(devices))) as pool:
        futures = {pool.submit(execute_one, workspace, out, config, job,
                               devices[i % len(devices)]): job
                   for i, job in enumerate(jobs)}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    results.sort(key=lambda row: (row["system"], row["bank_seed"], row["train_seed"]))
    failures = [r for r in results if r["status"] == "FAILED"]
    summary = {"status": STATUS if not failures else "PARTIAL_FAILURE",
               "experiment": EXPERIMENT, "jobs": len(jobs),
               "completed": len(results) - len(failures),
               "failures": failures, "results": results,
               "config_sha256": sha(config_path),
               "test_used_for_selection": False,
               "paper_faithful_result": False}
    if not subset:
        summary_path = out / EXPERIMENT / "summary.json"
        summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
