"""Complete every prelocked V58 training job with bounded CPU concurrency."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed

from rebuttal.train_gypj_missing_backbones_v58 import RUN, checked, train


def one(job):
    system, kind, variant, seed = job
    result = train(system, kind, variant, seed, "cpu")
    return {key: result[key] for key in ("system", "kind", "variant", "seed",
                                        "best_validation_mse", "training_seconds")}


def launch(workers):
    cfg, _ = checked()
    jobs = [(system, kind, variant, seed)
            for system, kind in cfg["cells"]
            for variant in cfg["variants"] for seed in cfg["seeds"]]
    pending = [job for job in jobs if not (
        RUN / job[0] / job[1] / job[2] / str(job[3]) / "metrics.json").exists()]
    print(json.dumps({"registered_jobs": len(jobs), "pending_jobs": len(pending),
                      "workers": workers}), flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(one, job): job for job in pending}
        for future in as_completed(futures):
            job = futures[future]
            try:
                print(json.dumps({"completed": future.result()}), flush=True)
            except Exception as exc:
                failures.append({"job": job, "error": repr(exc)})
                print(json.dumps({"failed": failures[-1]}), flush=True)
    completed = [job for job in jobs if (
        RUN / job[0] / job[1] / job[2] / str(job[3]) / "metrics.json").exists()]
    result = {"registered_jobs": len(jobs), "completed_jobs": len(completed),
              "failures": failures}
    print(json.dumps(result), flush=True)
    if failures or len(completed) != len(jobs):
        raise RuntimeError("V58 training matrix incomplete")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        parser.error("workers must lie in [1,12]")
    launch(args.workers)


if __name__ == "__main__":
    main()
