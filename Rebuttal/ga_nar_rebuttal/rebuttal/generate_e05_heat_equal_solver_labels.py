"""Generate a prospective Heat label pool matching nominal geometry solver calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def generate(workspace: Path, config_path: Path) -> dict:
    workspace, config_path = workspace.resolve(), config_path.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E05_HEAT_EQUAL_SOLVER_CALL_LABELS_V1" or
            config["system"] != "nonlinear_heat_fem" or
            config["solver_workers"] != 16 or
            config["continuation_calls_per_label"] != 4 or
            config["test_used_for_count_or_hyperparameters"]):
        raise ValueError("Heat extra-label protocol changed")
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    cost_path = root / config["geometry_cost_report"]
    cost = json.loads(cost_path.read_text())
    if (cost["status"] != "E05_HEAT_FRESH_GEOMETRY_COST_MEASURED" or
            cost["geometry_status"] != "resolved" or
            cost["test_used_for_budget_selection"] or
            cost["primary_budget_unit"] != "same_host_cpu_wall_clock_sec"):
        raise ValueError("Heat fresh geometry cost is incomplete")
    calls = cost["nominal_continuation_solver_calls"]
    count, remainder = divmod(calls, config["continuation_calls_per_label"])
    if remainder or count <= 0:
        raise ValueError("Heat solver-call budget cannot be matched exactly")
    output = root / config["output"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Heat extra labels already exist; audit the completed run")
    system = make_system(config["system"])
    rng = np.random.default_rng(config["sampler_seed"])
    q = rng.uniform(-1.0, 1.0, (count, system.parameter_dimension))
    chunks = np.array_split(q, config["solver_workers"])
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
                                     [(config["system"], chunk) for chunk in chunks])))
    wall = time.perf_counter() - started
    if z.shape != (count, system.state_dimension) or not np.isfinite(z).all():
        raise ValueError("Heat label generator returned incomplete states")
    output.mkdir(parents=True, exist_ok=True)
    labels_path = output / "labels.npz"
    np.savez_compressed(labels_path, q=q, z=z)
    summary = {"status": "E05_HEAT_EQUAL_SOLVER_LABELS_GENERATED_NOT_EVALUATED",
               "protocol_id": config["protocol_id"],
               "label_count": count, "sampler_seed": config["sampler_seed"],
               "solver_workers": config["solver_workers"],
               "label_wall_sec": wall,
               "geometry_wall_sec": cost["fresh_geometry_wall_sec"],
               "label_to_geometry_wall_ratio": wall / cost["fresh_geometry_wall_sec"],
               "nominal_label_solver_calls": count * config["continuation_calls_per_label"],
               "nominal_geometry_solver_calls": calls,
               "nominal_solver_calls_matched": True,
               "labels_sha256": sha(labels_path),
               "source_hashes": {"config": sha(config_path), "geometry_cost": sha(cost_path),
                                 "code": sha(Path(__file__))},
               "training_started": False,
               "test_used_for_selection": False,
               "paper_faithful_result": False,
               "scope": "Real Heat labels generated from the fixed train-distribution sampler. Nominal continuation call count matches measured fresh geometry actions; realized wall time is separately reported. Label residuals and split uniqueness must be verified before training."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    result = generate(args.workspace, args.config)
    print(json.dumps({key: result[key] for key in
                      ("status", "label_count", "label_wall_sec",
                       "nominal_solver_calls_matched")}, indent=2))


if __name__ == "__main__":
    main()
