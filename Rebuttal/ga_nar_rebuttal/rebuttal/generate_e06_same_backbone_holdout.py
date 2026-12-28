"""Freeze and generate independent real-solver operator-comparison labels."""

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
from rebuttal.run_e06_same_backbone import ROOT, SOURCE, dataset_path, sha


CONFIG = ROOT / "configs/gypj_same_backbone_holdout_v1.json"


def row_hashes(rows: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def prepare(manifest_path: Path) -> dict:
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    config = json.loads(CONFIG.read_text())
    if config["model_evaluation_started"] or config["test_or_holdout_used_for_selection"]:
        raise ValueError("holdout configuration allows outcome-based selection")
    assets = {"config": CONFIG,
              "operator_manifest": ROOT / "configs/gypj_e06_same_backbone_locked_v1.json",
              "generator": Path(__file__),
              "solver_code": ROOT.parents[1] / "ganar/data/dataset.py"}
    for system, spec in config["datasets"].items():
        assets[f"{system}:dataset"] = dataset_path(system)
        for index, relative in enumerate(spec["prior_pools"]):
            assets[f"{system}:pool:{index}"] = ROOT / relative
    manifest = {"status": "LOCKED_REAL_SOLVER_HOLDOUT_UNEVALUATED",
                "source_hashes": {key: sha(path) for key, path in assets.items()},
                "datasets": config["datasets"], "workers": config["workers"],
                "physical_label_residual_max": config["physical_label_residual_max"],
                "model_evaluation_started": False,
                "test_or_holdout_used_for_selection": False}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def generate(manifest_path: Path, output: Path, system: str) -> dict:
    config = json.loads(CONFIG.read_text())
    manifest = json.loads(manifest_path.read_text())
    if system not in config["datasets"] or manifest["source_hashes"]["generator"] != sha(Path(__file__)):
        raise ValueError("unlocked holdout generator or system")
    if output.exists():
        raise FileExistsError(output)
    spec = config["datasets"][system]
    source = dataset_path(system)
    if manifest["source_hashes"][f"{system}:dataset"] != sha(source):
        raise ValueError("dataset differs from the holdout lock")
    physical = make_system(system)
    rng = np.random.default_rng(spec["seed"])
    if system == "ieee118_acpf":
        scale = rng.uniform(.85, 1.15, (spec["count"], 1))
        epsilon = rng.uniform(-.05, .05, (spec["count"], physical.parameter_dimension))
        q = scale * (1 + epsilon)
    else:
        q = rng.uniform(-1, 1, (spec["count"], physical.parameter_dimension))
    keys = row_hashes(q)
    if len(keys) != spec["count"]:
        raise ValueError("new holdout includes duplicate physical inputs")
    with np.load(source, allow_pickle=False) as dataset:
        old = dataset["q"]
        overlaps = {split: len(keys & row_hashes(old[dataset[split].astype(int)]))
                    for split in ("train", "val", "test")}
    for index, relative in enumerate(spec["prior_pools"]):
        prior = ROOT / relative
        if manifest["source_hashes"][f"{system}:pool:{index}"] != sha(prior):
            raise ValueError("prior label pool changed")
        with np.load(prior, allow_pickle=False) as pool:
            overlaps[f"prior_pool_{index}"] = len(keys & row_hashes(pool["q"]))
    if any(overlaps.values()):
        raise ValueError(f"holdout overlaps an existing split or pool: {overlaps}")
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
                                     [(system, part) for part in np.array_split(q, config["workers"])])))
    wall = time.perf_counter() - started
    if z.shape != (len(q), physical.state_dimension) or not np.isfinite(z).all():
        raise ValueError("physical solver returned incomplete labels")
    residuals = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                            np.sqrt(physical.state_dimension)
                            for state, parameter in zip(z, q)])
    if residuals.max() > config["physical_label_residual_max"]:
        raise ValueError("physical solver labels exceed the locked residual limit")
    output.mkdir(parents=True)
    labels_path = output / "labels.npz"
    np.savez_compressed(labels_path, q=q, z=z)
    report = {"status": "REAL_SOLVER_LABELS_VERIFIED_MODEL_UNEVALUATED",
              "system": system, "count": len(q), "sampler_seed": spec["seed"],
              "exact_input_overlaps": overlaps,
              "max_physical_label_residual": float(residuals.max()),
              "solver_wall_seconds": wall,
              "manifest_sha256": sha(manifest_path), "labels_sha256": sha(labels_path),
              "model_evaluation_started": False}
    (output / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--system", choices=("ieee118_acpf", "nonlinear_heat_fem"))
    args = parser.parse_args()
    if args.prepare:
        report = prepare(args.manifest.resolve())
        print(json.dumps({"status": report["status"], "systems": list(report["datasets"])}, indent=2))
    else:
        if args.out is None or args.system is None:
            parser.error("--out and --system are required for label generation")
        report = generate(args.manifest.resolve(), args.out.resolve(), args.system)
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
