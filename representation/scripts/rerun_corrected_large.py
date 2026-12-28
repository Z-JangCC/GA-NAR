"""Rerun all large-system jobs under the corrected, matched data protocol.

The old results used 32/8 (full) or 8 (modular) training examples.  This
script only selects large-system jobs whose identities include the corrected
sampling-protocol version, prepares one shared bundle per system, then trains
jobs in GPU-sized batches.  Consolidation is deliberately performed once at
the end to avoid concurrent CSV writes.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import LARGE_SYSTEMS, ExperimentRunner, enumerate_jobs


FAMILIES = {
    "full": {"main", "physics_factorial", "all_physics_factorial", "ablation"},
    "modular": {"modular_main"},
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=("full", "modular"), required=True)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--rerun-all", action="store_true",
                        help="rerun every selected job, including an existing result")
    parser.add_argument("--all-systems", action="store_true",
                        help="for modular, include controlled, AC power, and Duffing too")
    parser.add_argument("--models", nargs="*", default=None,
                        help="optional model filter, e.g. --models ganr")
    parser.add_argument("--systems", nargs="*", default=None,
                        help="optional system filter")
    parser.add_argument("--all-families", action="store_true",
                        help="include every enumerated family for the selected systems")
    args = parser.parse_args()

    root = args.root.resolve()
    profile = get_profile(args.profile)
    runner = ExperimentRunner(root, profile, device="cpu")

    # Build each corrected bundle once before workers start.  The cache key
    # contains DATA_PROTOCOL_VERSION, so the historical low-sample .npz files
    # cannot be selected accidentally.
    prepare_systems = (
        sorted(args.systems) if args.systems
        else sorted(profile.systems) if args.all_systems
        else sorted(LARGE_SYSTEMS)
    )
    for system in prepare_systems:
        print(f"PREPARE {args.profile} {system}", flush=True)
        runner.get_bundle(system)

    selected_systems = set(args.systems) if args.systems else (
        set(profile.systems) if args.all_systems else set(LARGE_SYSTEMS)
    )
    jobs = [
        job for job in enumerate_jobs(profile)
        if job.system in selected_systems
        and (args.all_families or job.family in FAMILIES[args.profile])
        and (args.models is None or job.model in set(args.models))
        and (args.systems is None or job.system in set(args.systems))
        and (args.rerun_all or not (runner.job_dir / f"{job.job_id}.json").exists())
    ]
    print(f"SELECTED {len(jobs)} jobs for {args.profile}", flush=True)
    if args.prepare_only:
        return 0

    worker = r'''
from nonlinear_geometry.config import get_profile
from nonlinear_geometry.experiments import ExperimentRunner, enumerate_jobs
import sys
profile = get_profile(sys.argv[1])
root = sys.argv[2]
target = sys.argv[3]
runner = ExperimentRunner(root, profile, device="cuda:0")
for job in enumerate_jobs(profile):
    if job.job_id == target:
        runner.run_job(job, force=True)
        break
else:
    raise SystemExit(f"unknown job id: {target}")
'''
    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpu_ids:
        raise SystemExit("--gpus must contain at least one GPU id")
    env_base = os.environ.copy()
    env_base["PYTHONPATH"] = str(root / "src")
    for start in range(0, len(jobs), len(gpu_ids)):
        batch = jobs[start : start + len(gpu_ids)]
        processes = []
        for gpu, job in zip(gpu_ids, batch):
            env = env_base.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            processes.append(
                subprocess.Popen(
                    [sys.executable, "-c", worker, args.profile, str(root), job.job_id],
                    cwd=root,
                    env=env,
                )
            )
        codes = [process.wait() for process in processes]
        if any(code != 0 for code in codes):
            raise SystemExit(f"worker failure in batch starting at {start}: {codes}")
        print(f"COMPLETED {min(start + len(batch), len(jobs))}/{len(jobs)}", flush=True)

    runner.consolidate()
    print(f"CONSOLIDATED {args.profile}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
