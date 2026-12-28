"""Measure the full fresh IEEE v2 geometry pipeline in an isolated tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def measure(workspace: Path, config_path: Path) -> dict:
    workspace, config_path = workspace.resolve(), config_path.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_IEEE_FULL_GEOMETRY_COST_V1" or
            config["system"] != "ieee118_acpf_v2" or config["centers"] != 1024 or
            config["score_workers"] != 8 or config["allocation_workers"] != 8 or
            config["test_used_for_selection"] or config["paper_faithful_result"]):
        raise ValueError("IEEE full geometry cost protocol changed")
    dataset = workspace / config["dataset"]
    reference = workspace / config["reference_geometry"]
    output_workspace = workspace / config["output_workspace"]
    out = output_workspace / "data_store/geometry" / config["system"]
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("fresh IEEE full geometry output exists; audit it instead")
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONPATH"] = str(workspace / "Rebuttal/ga_nar_rebuttal") + ":" + str(workspace)
    commands = [
        [sys.executable, "-m", "rebuttal.build_ieee_geometry_v2", "--dataset", str(dataset),
         "--out", str(out), "--centers", "1024", "--workers", "8", "--chunk-size", "8"],
        [sys.executable, "-m", "rebuttal.finalize_ieee_geometry_v2", "--dataset", str(dataset),
         "--score-root", str(out), "--workers", "8", "--chunk-size", "16"],
    ]
    stages = []
    total_started = time.perf_counter()
    for index, command in enumerate(commands):
        started = time.perf_counter()
        completed = subprocess.run(command, cwd=workspace, env=env,
                                   text=True, capture_output=True)
        wall = time.perf_counter() - started
        log = out / f"stage_{index + 1}.log"
        log.write_text(completed.stdout + "\n--- stderr ---\n" + completed.stderr)
        stages.append({"command": command, "exit_code": completed.returncode,
                       "wall_sec": wall, "log_sha256": sha(log)})
        if completed.returncode != 0:
            (out / "failed_stage.json").write_text(json.dumps(stages, indent=2) + "\n")
            raise RuntimeError(f"IEEE full geometry stage {index + 1} failed: {log}")
    total_wall = time.perf_counter() - total_started
    with (np.load(out / "geometry.npz", allow_pickle=False) as fresh,
          np.load(reference / "geometry.npz", allow_pickle=False) as archived):
        center_match = np.array_equal(fresh["center_indices"], archived["center_indices"])
        max_state_difference = float(np.max(np.abs(fresh["states"] - archived["states"])))
    fresh_meta = json.loads((out / "geometry.json").read_text())
    reference_meta = json.loads((reference / "geometry.json").read_text())
    projector_difference = float(np.max(np.abs(np.asarray(fresh_meta["projector"]) -
                                                np.asarray(reference_meta["projector"]))))
    if (not center_match or max_state_difference > 1e-12 or
            projector_difference > 1e-9 or fresh_meta["rank"] != reference_meta["rank"]):
        raise ValueError("fresh IEEE geometry differs from the archived v2 bank")
    report = {
        "status": "PASS_FULL_FRESH_IEEE_V2_GEOMETRY_COST",
        "protocol_id": config["protocol_id"],
        "full_wall_sec": total_wall,
        "stages": stages,
        "centers": config["centers"],
        "nominal_continuation_calls": 327680,
        "jvp_factorizations": 81920,
        "linear_rhs_actions": 655360,
        "center_indices_match_reference": center_match,
        "max_state_difference": max_state_difference,
        "max_projector_difference": projector_difference,
        "rank": int(fresh_meta["rank"]),
        "test_used_for_selection": False,
        "paper_faithful_result": False,
        "source_sha256": {"config": sha(config_path), "dataset": sha(dataset),
                          "reference_geometry": sha(reference / "geometry.npz"),
                          "fresh_geometry": sha(out / "geometry.npz"),
                          "fresh_metadata": sha(out / "geometry.json"),
                          "code": sha(Path(__file__))},
        "scope": "Fresh full IEEE 180-output v2 descriptor construction from process startup through final serialization and gate recomputation. This is a compatible proxy for, not a measured replay of, the archived 181-output Table 3 geometry build."
    }
    (out / "cost_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report = measure(args.workspace, args.config)
    print(json.dumps({"status": report["status"], "full_wall_sec": report["full_wall_sec"],
                      "stages": [stage["wall_sec"] for stage in report["stages"]]}, indent=2))


if __name__ == "__main__":
    main()
