"""Time a fresh, full Heat geometry build using the original project path."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from ganar.nrgd.build_geometry import build_geometry


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(workspace: Path, config_path: Path) -> dict:
    workspace, config_path = workspace.resolve(), config_path.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E05_HEAT_FRESH_GEOMETRY_COST_V2" or
            config["system"] != "nonlinear_heat_fem" or
            config["geometry_centers"] != 512 or config["workers"] != 16 or
            config["test_used_for_budget_selection"]):
        raise ValueError("Heat geometry cost protocol changed")
    dataset = workspace / config["dataset"]
    reference_meta = workspace / config["reference_geometry_meta"]
    reference = json.loads(reference_meta.read_text())
    source_protocol = sha(workspace / "protocol.yaml")
    if reference["protocol_hash"] != source_protocol:
        raise ValueError("archived Heat geometry uses a different source protocol")
    output = workspace / "Rebuttal/ga_nar_rebuttal" / config["output"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Heat geometry cost output exists; verify before rerunning")
    with np.load(dataset, allow_pickle=False) as data:
        if (len(data["train"]) != config["original_train_count"] or
                len(data["val"]) != 1000 or len(data["test"]) != 1000):
            raise ValueError("Heat training protocol differs from cost config")
    output.mkdir(parents=True, exist_ok=True)
    old_cwd = Path.cwd()
    started = time.perf_counter()
    try:
        os.chdir(workspace)
        geometry = build_geometry(config["system"], root=output,
                                  formal=True, workers=config["workers"])
    finally:
        os.chdir(old_cwd)
    wall = time.perf_counter() - started
    metadata = output / config["system"] / "geometry.json"
    bank = output / config["system"] / "geometry.npz"
    if not metadata.exists() or not bank.exists():
        raise ValueError("fresh Heat geometry build produced no bank")
    if geometry["protocol_hash"] != source_protocol:
        raise ValueError("fresh Heat geometry used a fallback protocol")
    with np.load(bank, allow_pickle=False) as arrays:
        valid = arrays["valid"]
        centers = arrays["centers"]
        allocation = arrays["raw_allocation"]
    if len(centers) != 512 or valid.shape != (512, 4, 8):
        raise ValueError("fresh Heat geometry bank has wrong shape")
    score_responses = 512 * 4 * 8
    allocation_responses = 512 * 8 if geometry["status"] == "resolved" else 0
    if geometry["status"] == "resolved" and allocation.shape != (512, 8, 8):
        raise ValueError("fresh Heat allocation bank has wrong shape")
    report = {"status": "E05_HEAT_FRESH_GEOMETRY_COST_V2_MEASURED",
              "protocol_id": config["protocol_id"],
              "geometry_status": geometry["status"],
              "fresh_geometry_wall_sec": wall,
              "centers": len(centers), "score_responses": score_responses,
              "allocation_responses": allocation_responses,
              "score_response_coverage": float(valid.mean()),
              "primary_budget_unit": config["primary_budget_unit"],
              "nominal_continuation_solver_calls": 8 * (score_responses + allocation_responses),
              "jvp_factorizations": 2 * (score_responses + allocation_responses),
              "linear_rhs_actions": 16 * (score_responses + allocation_responses),
              "test_used_for_budget_selection": False,
              "training_started": False,
              "source_hashes": {"config": sha(config_path), "dataset": sha(dataset),
                                "geometry_meta": sha(metadata), "geometry_bank": sha(bank),
                                "protocol": source_protocol,
                                "reference_geometry_meta": sha(reference_meta),
                                "builder_code": sha(workspace / "ganar/nrgd/build_geometry.py"),
                                "recording_code": sha(Path(__file__))},
              "scope": "Fresh full-system Heat geometry construction under 16 CPU workers. Wall time covers center selection, all response scores, projector/eigen analysis and allocation when resolved; model training is excluded. Nominal counts follow two endpoints and four continuation steps per response."}
    (output / "cost_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.workspace, args.config)
    print(json.dumps({key: report[key] for key in
                      ("status", "geometry_status", "fresh_geometry_wall_sec",
                       "nominal_continuation_solver_calls")}, indent=2))


if __name__ == "__main__":
    main()
