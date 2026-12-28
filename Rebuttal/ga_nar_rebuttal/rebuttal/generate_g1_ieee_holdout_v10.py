"""Generate a new real-solver IEEE holdout before revised physics training."""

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


def generate(root: Path, config_path: Path) -> dict:
    root, config_path = root.resolve(), config_path.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "G1_IEEE_REVISED_PHYSICS_HOLDOUT_V10" or
            config["system"] != "ieee118_acpf" or config["count"] != 2000 or
            config["solver_workers"] != 8 or
            config["test_used_for_training_or_hyperparameters"]):
        raise ValueError("V10 holdout protocol changed")
    source_path = root / config["source_dataset"]
    output = root / config["output"]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V10 holdout exists; verify before restarting")
    system = make_system("ieee118_acpf")
    rng = np.random.default_rng(config["sampler_seed"])
    scale = rng.uniform(.85, 1.15, (config["count"], 1))
    epsilon = rng.uniform(-.05, .05, (config["count"], system.parameter_dimension))
    q = scale * (1 + epsilon)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
                                     [("ieee118_acpf", values)
                                      for values in np.array_split(q, config["solver_workers"])])))
    wall = time.perf_counter() - started
    if z.shape != (2000, system.state_dimension) or not np.isfinite(z).all():
        raise ValueError("V10 real-solver holdout is incomplete")
    output.mkdir(parents=True, exist_ok=True)
    labels_path = output / "labels.npz"
    np.savez_compressed(labels_path, q=q, z=z)
    report = {"status": "G1_IEEE_V10_REAL_SOLVER_HOLDOUT_GENERATED_NOT_EVALUATED",
              "count": len(q), "sampler_seed": config["sampler_seed"],
              "solver_workers": config["solver_workers"],
              "label_wall_sec": wall,
              "nominal_continuation_solver_calls": 10 * len(q),
              "test_used_for_training_or_hyperparameters": False,
              "model_evaluation_started": False,
              "source_hashes": {"config": sha(config_path),
                                "dataset": sha(source_path),
                                "labels": sha(labels_path),
                                "code": sha(Path(__file__))},
              "scope": "Independent real IEEE solver holdout fixed before V10 model selection. Validation and training continue to use the original splits; no model prediction or holdout outcome is evaluated here."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.root, args.config)
    print(json.dumps({"status": report["status"], "count": report["count"],
                      "label_wall_sec": report["label_wall_sec"]}, indent=2))


if __name__ == "__main__":
    main()
