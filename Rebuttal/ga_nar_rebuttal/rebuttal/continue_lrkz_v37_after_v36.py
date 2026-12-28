"""Run V37 only after all scale-0.1 IEEE checkpoints are frozen."""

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


def wait_for_models(root: Path, timeout_seconds: int) -> Path:
    path = root / "rebuttal_runs/LRKZ_IEEE_MODULATION_TRAIN_V36/launch_summary.json"
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if path.is_file():
            summary = json.loads(path.read_text())
            if (summary["expected_jobs"] != 54 or summary["finished_jobs"] != 54 or
                    summary["passed_processes"] != 54 or summary["failed_processes"] != 0 or
                    summary["test_used_for_selection"]):
                raise ValueError("V36 training did not complete cleanly")
            return path
        time.sleep(10)
    raise TimeoutError("V36 did not freeze before V37 wait deadline")


def execute(command: list[str], environment: dict[str, str]) -> None:
    print("RUN", " ".join(command), flush=True)
    subprocess.run(command, env=environment, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=28800)
    parser.add_argument("--resume-after-verified-v37", action="store_true")
    args = parser.parse_args()
    workspace, root = args.workspace.resolve(), args.root.resolve()
    if args.timeout_seconds <= 0:
        raise ValueError("timeout must be positive")
    print("WAIT V36 54/54 model freeze", flush=True)
    launch_path = wait_for_models(root, args.timeout_seconds)
    environment = dict(os.environ, PYTHONPATH=f"{workspace}:{root}",
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    base = [sys.executable, "-m"]
    execute(base + ["rebuttal.verify_lrkz_ieee_modulation_v36", "--root", str(root),
                    "--out", str(root / "audits/lrkz_ieee_modulation_v36_training_verification.json")], environment)
    if args.resume_after_verified_v37:
        labels_path = root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_V37/summary.json"
        evaluated_path = root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_EVAL_V37/summary.json"
        labels, evaluated = (json.loads(path.read_text()) for path in (labels_path, evaluated_path))
        if (labels["status"] != "LRKZ_V37_NEW_IEEE_REAL_SOLVER_LABELS_UNEVALUATED" or
                not labels["models_frozen_before_holdout_generation"] or
                evaluated["status"] != "LRKZ_V37_SCALE_POINT_ONE_IEEE_FROZEN_MODELS_NEW_HOLDOUT_EVALUATED" or
                evaluated["models"] != 54 or evaluated["activations"] != 6 or
                evaluated["source_hashes"]["labels_summary"] != sha(labels_path)):
            raise ValueError("V37 resume requires complete frozen labels and evaluation")
        print("REUSE completed V37 labels and 54-model evaluation", flush=True)
    else:
        execute(base + ["rebuttal.generate_lrkz_ieee_modulation_holdout_v37",
                        "--root", str(root),
                        "--config", str(root / "configs/lrkz_ieee_modulation_holdout_v37.json"),
                        "--out", str(root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_V37")], environment)
        execute(base + ["rebuttal.evaluate_lrkz_ieee_modulation_v37",
                        "--root", str(root),
                        "--config", str(root / "configs/lrkz_ieee_modulation_holdout_v37.json"),
                        "--out", str(root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_EVAL_V37")], environment)
    execute(base + ["rebuttal.verify_lrkz_ieee_modulation_v37",
                    "--root", str(root),
                    "--out", str(root / "audits/lrkz_ieee_modulation_v37_holdout_verification.json")], environment)
    execute(base + ["rebuttal.build_lrkz_ieee_modulation_v37_table",
                    "--evaluation", str(root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_EVAL_V37/summary.json"),
                    "--verification", str(root / "audits/lrkz_ieee_modulation_v37_holdout_verification.json"),
                    "--out-json", str(root / "outputs/result_tables/lrkz_ieee_modulation_v37.json"),
                    "--out-md", str(root / "outputs/result_tables/lrkz_ieee_modulation_v37.md"),
                    "--out-csv", str(root / "outputs/result_tables/lrkz_ieee_modulation_v37_seeds.csv")], environment)
    artifacts = [
        launch_path,
        root / "audits/lrkz_ieee_modulation_v36_training_verification.json",
        root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_V37/summary.json",
        root / "rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_EVAL_V37/summary.json",
        root / "audits/lrkz_ieee_modulation_v37_holdout_verification.json",
        root / "outputs/result_tables/lrkz_ieee_modulation_v37.json",
        root / "outputs/result_tables/lrkz_ieee_modulation_v37.md",
        root / "outputs/result_tables/lrkz_ieee_modulation_v37_seeds.csv",
    ]
    result = {"status": "PASS_LRKZ_V36_TO_V37_IEEE_MODULATION_PIPELINE",
              "files": {str(path.relative_to(root)): sha(path) for path in artifacts},
              "controller_code_sha256": sha(Path(__file__)),
              "original_appendix_j_certified": False}
    (root / "audits/lrkz_v36_v37_pipeline_summary.json").write_text(
        json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "files": len(artifacts)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
