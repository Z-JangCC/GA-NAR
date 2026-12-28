"""Run the frozen V33 holdout pipeline only after all V32 models finish."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def wait_for_complete_training(root: Path, timeout_seconds: int) -> Path:
    path = root / "rebuttal_runs/LRKZ_FULL18_ACTIVE_TRAIN_V32/launch_summary.json"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if path.is_file():
            report = json.loads(path.read_text())
            if (report["expected_jobs"] != 162 or report["finished_jobs"] != 162 or
                    report["passed_processes"] != 162 or report["failed_processes"] != 0 or
                    report["test_used_for_selection"]):
                raise ValueError("V32 launched cohort is incomplete or failed")
            return path
        time.sleep(10)
    raise TimeoutError("V32 training did not finalize within the locked wait")


def run_command(command: list[str], environment: dict[str, str]) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, env=environment, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=28800)
    parser.add_argument("--resume-after-verified-v33", action="store_true")
    args = parser.parse_args()
    workspace, root = args.workspace.resolve(), args.root.resolve()
    if args.timeout_seconds <= 0:
        raise ValueError("timeout must be positive")
    print("WAIT V32 162/162 checkpoint freeze", flush=True)
    launch_path = wait_for_complete_training(root, args.timeout_seconds)
    environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    base = [sys.executable, "-m"]
    run_command(base + ["rebuttal.verify_lrkz_full18_v32", "--root", str(root),
                        "--out", str(root / "audits/lrkz_full18_v32_training_verification.json")], environment)
    if args.resume_after_verified_v33:
        labels = json.loads((root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/summary.json").read_text())
        evaluated = json.loads((root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_EVAL_V33/summary.json").read_text())
        if (labels["status"] != "LRKZ_FULL18_V33_FRESH_REAL_SOLVER_LABELS_GENERATED_UNEVALUATED" or
                not labels["models_frozen_before_holdout_generation"] or
                evaluated["status"] != "LRKZ_FULL18_V33_FROZEN_MODELS_FRESH_HOLDOUT_EVALUATED" or
                evaluated["models"] != 162 or evaluated["settings"] != 18 or
                evaluated["source_hashes"]["labels_summary"] !=
                sha(root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/summary.json")):
            raise ValueError("V33 resume requires complete frozen labels and evaluation")
        print("REUSE completed V33 labels and 162-model evaluation", flush=True)
    else:
        run_command(base + ["rebuttal.generate_lrkz_full18_holdout_v33",
                            "--workspace", str(workspace), "--root", str(root),
                            "--config", str(root / "configs/lrkz_full18_holdout_v33.json"),
                            "--out", str(root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33")], environment)
        run_command(base + ["rebuttal.evaluate_lrkz_full18_v33",
                            "--workspace", str(workspace), "--root", str(root),
                            "--config", str(root / "configs/lrkz_full18_holdout_v33.json"),
                            "--out", str(root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_EVAL_V33")], environment)
    run_command(base + ["rebuttal.verify_lrkz_full18_v33",
                        "--workspace", str(workspace), "--root", str(root),
                        "--out", str(root / "audits/lrkz_full18_v33_holdout_verification.json")], environment)
    run_command(base + ["rebuttal.build_lrkz_full18_v33_table",
                        "--evaluation", str(root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_EVAL_V33/summary.json"),
                        "--verification", str(root / "audits/lrkz_full18_v33_holdout_verification.json"),
                        "--out-json", str(root / "outputs/result_tables/lrkz_full18_v33.json"),
                        "--out-md", str(root / "outputs/result_tables/lrkz_full18_v33.md"),
                        "--out-csv", str(root / "outputs/result_tables/lrkz_full18_v33_seeds.csv")], environment)
    artifacts = [
        launch_path,
        root / "audits/lrkz_full18_v32_training_verification.json",
        root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/summary.json",
        root / "rebuttal_runs/LRKZ_FULL18_HOLDOUT_EVAL_V33/summary.json",
        root / "audits/lrkz_full18_v33_holdout_verification.json",
        root / "outputs/result_tables/lrkz_full18_v33.json",
        root / "outputs/result_tables/lrkz_full18_v33.md",
        root / "outputs/result_tables/lrkz_full18_v33_seeds.csv",
    ]
    result = {"status": "PASS_LRKZ_V32_TO_V33_COMPLETE_PIPELINE",
              "files": {str(path.relative_to(root)): sha(path) for path in artifacts},
              "controller_code_sha256": sha(Path(__file__)),
              "appendix_j_certified": False}
    (root / "audits/lrkz_v32_v33_pipeline_summary.json").write_text(
        json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "files": len(artifacts)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
