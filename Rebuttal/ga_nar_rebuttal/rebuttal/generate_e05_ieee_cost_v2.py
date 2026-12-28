"""Generate a prespecified IEEE label pool with fixed solver concurrency."""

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
    if (config["protocol_id"] != "E05_IEEE_LABEL_COST_CALIBRATION_V2" or
            config["system"] != "ieee118_acpf" or config["label_count"] != 20000 or
            config["solver_workers"] != 8 or config["test_used_for_selection"]):
        raise ValueError("E05 v2 cost calibration config changed")
    output = workspace / "Rebuttal/ga_nar_rebuttal" / config["output_path"]
    if (output / "labels.npz").exists():
        raise FileExistsError("E05 v2 labels already exist; audit the completed run")
    system = make_system(config["system"])
    rng = np.random.default_rng(config["sampler_seed"])
    count, workers = config["label_count"], config["solver_workers"]
    scale = rng.uniform(0.85, 1.15, (count, 1))
    eps = rng.uniform(-0.05, 0.05, (count, system.parameter_dimension))
    q = scale * (1.0 + eps)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
                                     [(config["system"], chunk) for chunk in np.array_split(q, workers)])))
    wall = time.perf_counter() - started
    if z.shape != (count, system.state_dimension) or not np.isfinite(z).all():
        raise ValueError("E05 v2 generated states are incomplete")
    output.mkdir(parents=True, exist_ok=True)
    data_path = output / "labels.npz"
    np.savez_compressed(data_path, q=q, z=z)
    report = {"status": "E05_IEEE_COST_CALIBRATION_LABELS_GENERATED_NOT_EVALUATED",
              "protocol_id": config["protocol_id"], "label_count": count,
              "sampler_seed": config["sampler_seed"], "solver_workers": workers,
              "label_wall_sec": wall,
              "geometry_reference_wall_sec": config["geometry_reference_wall_sec"],
              "label_to_geometry_wall_ratio": wall / config["geometry_reference_wall_sec"],
              "nominal_continuation_solver_calls": 10 * count,
              "labels_sha256": sha(data_path), "config_sha256": sha(config_path),
              "code_sha256": sha(Path(__file__)),
              "training_started": False, "test_used_for_selection": False,
              "budget_claim_certified": False,
              "scope": "Prospectively fixed count and concurrency. Realized wall time and label quality must be audited before any cost comparison."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.workspace, args.config)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
