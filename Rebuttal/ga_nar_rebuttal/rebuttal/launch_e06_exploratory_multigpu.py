"""Launch an exploratory E06 comparator matrix on the archived release data.

The release protocol and geometry are recorded per run, but this matrix is
explicitly exploratory: it cannot certify G1/G2 or a paper-faithful GA-NAR
claim. Outputs are written below the rebuttal run directory only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
METHODS = ("pm_relu", "generic_geometry_relu", "ganar_relu")
SEEDS = (0, 1, 2)
STATUS = "EXPLORATORY_E06_RELEASE_PROTOCOL_NOT_PAPER_CLAIM"


def run_one(job: tuple[str, str, int], release: Path, output_root: Path,
            epochs: int, gpu: int) -> dict:
    system, method, seed = job
    target = output_root / "results" / system / method / str(seed)
    metrics = target / "metrics.json"
    command = [sys.executable, "-m", "ganar_lw_independent.run_one",
               "--system", system, "--model", method, "--seed", str(seed),
               "--epochs", str(epochs), "--device", f"cuda:{gpu}",
               "--output-root", str(output_root)]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(release / "src")
    if metrics.exists():
        return {"system": system, "method": method, "seed": seed,
                "gpu": gpu, "status": "REUSED_EXISTING_ARTIFACT",
                "metrics": str(metrics)}
    completed = subprocess.run(command, cwd=release, env=environment,
                               text=True, capture_output=True)
    log = target / "launcher.log"
    target.mkdir(parents=True, exist_ok=True)
    log.write_text(completed.stdout + "\n--- stderr ---\n" + completed.stderr)
    if completed.returncode != 0 or not metrics.exists():
        return {"system": system, "method": method, "seed": seed,
                "gpu": gpu, "status": "FAILED", "returncode": completed.returncode,
                "log": str(log)}
    return {"system": system, "method": method, "seed": seed,
            "gpu": gpu, "status": STATUS, "metrics": str(metrics),
            "log": str(log)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    release, output_root = args.release.resolve(), args.out.resolve()
    if not (release / "src/ganar_lw_independent/run_one.py").is_file():
        raise FileNotFoundError("release src/ganar_lw_independent/run_one.py")
    gpus = [int(value) for value in args.gpus.split(",") if value.strip()]
    jobs = [(system, method, seed) for system in SYSTEMS
            for method in METHODS for seed in SEEDS]
    output_root.mkdir(parents=True, exist_ok=True)
    assignments = [(job, gpus[index % len(gpus)]) for index, job in enumerate(jobs)]
    results = []
    with ThreadPoolExecutor(max_workers=min(args.workers, len(assignments))) as pool:
        futures = {pool.submit(run_one, job, release, output_root, args.epochs, gpu): (job, gpu)
                   for job, gpu in assignments}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    results.sort(key=lambda row: (row["system"], row["method"], row["seed"]))
    failed = [row for row in results if row["status"] == "FAILED"]
    summary = {"status": STATUS if not failed else "EXPLORATORY_E06_PARTIAL_FAILURE",
               "release_root": str(release), "output_root": str(output_root),
               "systems": list(SYSTEMS), "methods": list(METHODS), "seeds": list(SEEDS),
               "jobs": len(results), "completed": len(results) - len(failed),
               "failed": len(failed), "epochs": args.epochs,
               "test_used_for_selection": False, "paper_faithful_result": False,
               "same_protocol_as_release": True,
               "claim_boundary": "Release-data comparator replay only; no G1/G2/Appendix J certification and no paper-faithful GA-NAR ranking.",
               "results": results}
    (output_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in
                      ("status", "jobs", "completed", "failed", "methods", "seeds")}, indent=2))
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
