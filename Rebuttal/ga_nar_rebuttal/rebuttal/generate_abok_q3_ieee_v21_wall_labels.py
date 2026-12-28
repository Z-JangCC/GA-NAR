"""Generate an independently validated IEEE extra-label pool for the V21 cost."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def row_hashes(rows: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
            for row in rows}


def run(workspace: Path, config_path: Path, dry_run: bool) -> dict:
    workspace, config_path = workspace.resolve(), config_path.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_IEEE_V21_WALL_BUDGET_LABELS_V1" or
            config["system"] != "ieee118_acpf" or config["label_count"] != 80000 or
            config["solver_workers"] != 8 or config["test_used_for_selection"]):
        raise ValueError("V21 label-budget protocol changed")
    dataset_path = workspace / config["source_dataset"]
    v2_path = workspace / config["v2_geometry_dataset"]
    pool_paths = [workspace / relative for relative in config["prior_pools"]]
    gate_path = workspace / config["v21_gate_summary"]
    gate = json.loads(gate_path.read_text())
    if (gate["status"] != "V21_REVISED_GATE_PASS" or not gate["all_numeric_pass"] or
            gate["test_used_for_selection"] or not gate["disjoint_from_previous_banks"]):
        raise ValueError("V21 reference gate is incomplete")
    output = workspace / config["output"]
    if output.exists():
        raise FileExistsError(output)
    system = make_system("ieee118_acpf")
    rng = np.random.default_rng(config["sampler_seed"])
    n = config["label_count"]
    scale = rng.uniform(.85, 1.15, (n, 1))
    perturb = rng.uniform(-.05, .05, (n, system.parameter_dimension))
    q = scale * (1 + perturb)
    with np.load(dataset_path, allow_pickle=False) as dataset:
        original = dataset["q"]
        splits = {name: dataset[name].astype(int) for name in ("train", "val", "test")}
    with np.load(v2_path, allow_pickle=False) as geometry:
        if not np.array_equal(original, geometry["q"]) or any(
                not np.array_equal(splits[name], geometry[name]) for name in splits):
            raise ValueError("Original and v2 IEEE input/split data differ")
        removed = geometry["removed_output_indices"].astype(int)
        fixed = geometry["fixed_output_values"]
    overlaps = {name: len(row_hashes(q) & row_hashes(original[index]))
                for name, index in splits.items()}
    for i, path in enumerate(pool_paths):
        with np.load(path, allow_pickle=False) as prior:
            overlaps[f"prior_{i}"] = len(row_hashes(q) & row_hashes(prior["q"]))
    if len(row_hashes(q)) != n or any(overlaps.values()):
        raise ValueError("V21 extra labels overlap a protected pool or split")
    source = {"config": sha(config_path), "dataset": sha(dataset_path),
              "v2_geometry_dataset": sha(v2_path),
              "v21_gate": sha(gate_path), "code": sha(Path(__file__))}
    source.update({f"prior_{i}": sha(path) for i, path in enumerate(pool_paths)})
    if dry_run:
        return {"status": "V21_LABEL_DRY_RUN", "count": n,
                "split_and_pool_overlaps": overlaps,
                "v21_response_stage_wall_sec": gate["global_wall_sec"] + gate["allocation_wall_sec"],
                "source_sha256": source}
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
        z = np.concatenate(list(pool.map(
            _generate_chunk, [("ieee118_acpf", part) for part in
                              np.array_split(q, config["solver_workers"])])))
    wall = time.perf_counter() - started
    if z.shape != (n, system.state_dimension) or not np.isfinite(z).all():
        raise ValueError("V21 extra-label solver output incomplete")
    if not np.allclose(z[:, removed], fixed, rtol=0, atol=1e-10):
        raise ValueError("V21 extra-label fixed state coordinate differs")
    residual = np.asarray([
        np.linalg.norm(system.residual(state, forcing)) / math.sqrt(system.state_dimension)
        for state, forcing in zip(z, q)])
    if not np.isfinite(residual).all() or residual.max() > 1e-8:
        raise ValueError("V21 extra labels contain failed physical solutions")
    output.mkdir(parents=True)
    label_path = output / "labels.npz"
    np.savez_compressed(label_path, q=q, z=z)
    report = {"status": "PASS_V21_BUDGET_IEEE_PHYSICAL_LABELS",
              "label_count": n, "label_wall_sec": wall,
              "v21_response_stage_wall_sec": gate["global_wall_sec"] + gate["allocation_wall_sec"],
              "label_to_v21_response_stage_wall_ratio": wall / (gate["global_wall_sec"] + gate["allocation_wall_sec"]),
              "nominal_label_calls": n * config["nominal_continuation_calls_per_label"],
              "max_physical_residual": float(residual.max()),
              "median_physical_residual": float(np.median(residual)),
              "split_and_pool_overlaps": overlaps,
              "test_used_for_selection": False,
              "source_sha256": {**source, "labels": sha(label_path)},
              "scope": config["scope"]}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = run(args.workspace, args.config, args.dry_run)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
