"""Prelock and generate physical response-stress samples for all operators."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.run_e06_same_backbone import (
    ROOT, SOURCE, SEEDS, VARIANTS, dataset_path, original_checkpoint, sha)
from rebuttal.run_e06_same_backbone_kuramoto import sources as kuramoto_sources


CONFIG = ROOT / "configs/gypj_e06_same_backbone_stress_v1.json"


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def dataset_file(system):
    return (SOURCE / "data_store/processed/kuramoto64/dataset.npz"
            if system == "kuramoto64" else dataset_path(system))


def checkpoint_paths(system):
    files = {}
    for seed in SEEDS:
        files[f"original_{seed}"] = (kuramoto_sources(seed)["backbone"]
                                     if system == "kuramoto64" else
                                     original_checkpoint(system, seed))
        for variant in VARIANTS:
            files[f"{variant}_{seed}"] = (ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_KURAMOTO_V1"
                                           / variant / str(seed) / "checkpoint.pt"
                                           if system == "kuramoto64" else
                                           ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_V1"
                                           / system / variant / str(seed) / "checkpoint.pt")
    return files


def prepare(path: Path):
    if path.exists():
        raise FileExistsError(path)
    config = json.loads(CONFIG.read_text())
    if config["model_evaluation_started"] or config["model_or_hyperparameter_selection_allowed"]:
        raise ValueError("stress protocol permits outcome-based model selection")
    sources = {"config": CONFIG,
               "generator": Path(__file__),
               "physics_code": ROOT.parents[1] / "ganar/data/dataset.py"}
    for system in config["systems"]:
        sources[f"{system}:dataset"] = dataset_file(system)
        sources[f"{system}:iid_holdout"] = (ROOT /
            "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_HOLDOUT_V1" / system / "labels.npz")
        sources.update({f"{system}:{name}": file
                        for name, file in checkpoint_paths(system).items()})
    result = {"status": "LOCKED_STRESS_SAMPLES_AND_FROZEN_OPERATOR_MODELS",
              "systems": config["systems"], "source_hashes": {key: sha(file)
                                                         for key, file in sources.items()},
              "workers": config["workers"],
              "physical_label_residual_max": config["physical_label_residual_max"],
              "model_evaluation_started": False,
              "model_or_hyperparameter_selection_allowed": False,
              "scope": config["scope"]}
    path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def generate(manifest_path: Path, system: str, output: Path):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(CONFIG.read_text())
    manifest = json.loads(manifest_path.read_text())
    spec = config["systems"][system]
    if (manifest["source_hashes"]["config"] != sha(CONFIG) or
            manifest["source_hashes"]["generator"] != sha(Path(__file__)) or
            manifest["model_evaluation_started"]):
        raise ValueError("stress source or model lock changed")
    for name, file in checkpoint_paths(system).items():
        if manifest["source_hashes"][f"{system}:{name}"] != sha(file):
            raise ValueError(f"frozen operator checkpoint changed: {name}")
    physical = make_system(system)
    rng = np.random.default_rng(spec["seed"])
    if system == "ieee118_acpf":
        scale = np.concatenate((rng.uniform(.78, .84, spec["count"] // 2),
                                rng.uniform(1.16, 1.22, spec["count"] // 2)))[:, None]
        q = scale * (1 + rng.uniform(-.05, .05, (spec["count"], 99)))
        with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
            z = np.concatenate(list(pool.map(_generate_chunk,
                                         [(system, part) for part in
                                          np.array_split(q, config["workers"])])))
    elif system == "kuramoto64":
        z = (rng.choice(np.asarray([-1., 1.]), size=(spec["count"], 63))
             * rng.uniform(.30, .38, size=(spec["count"], 63)))
        q = np.asarray([physical.parameter_from_state(state) for state in z])
    else:
        q = (rng.choice(np.asarray([-1., 1.]), size=(spec["count"], 16))
             * rng.uniform(1.0, 1.25, size=(spec["count"], 16)))
        with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
            z = np.concatenate(list(pool.map(_generate_chunk,
                                         [(system, part) for part in
                                          np.array_split(q, config["workers"])])))
    if z.shape != (len(q), physical.state_dimension) or not np.isfinite(z).all():
        raise ValueError("stress solver did not produce complete states")
    residuals = np.asarray([
        np.linalg.norm(physical.residual(state, parameter)) /
        math.sqrt(physical.state_dimension)
        for state, parameter in zip(z, q)])
    if residuals.max() > config["physical_label_residual_max"]:
        raise ValueError("stress labels do not satisfy the physical equations")
    new = row_hashes(q)
    if len(new) != len(q):
        raise ValueError("duplicate stress inputs")
    with np.load(dataset_file(system), allow_pickle=False) as data:
        overlaps = {split: len(new & row_hashes(data["q"][data[split].astype(int)]))
                    for split in ("train", "val", "test")}
    iid = ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_HOLDOUT_V1" / system / "labels.npz"
    if manifest["source_hashes"][f"{system}:iid_holdout"] != sha(iid):
        raise ValueError("IID holdout changed")
    with np.load(iid, allow_pickle=False) as data:
        overlaps["same_backbone_iid_holdout"] = len(new & row_hashes(data["q"]))
    if any(overlaps.values()):
        raise ValueError(f"stress inputs overlap old splits: {overlaps}")
    output.mkdir(parents=True)
    labels = output / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "PHYSICAL_STRESS_LABELS_VERIFIED_MODEL_UNEVALUATED",
              "system": system, "count": len(q), "seed": spec["seed"],
              "max_physical_label_residual": float(residuals.max()),
              "exact_input_overlaps": overlaps,
              "labels_sha256": sha(labels), "manifest_sha256": sha(manifest_path),
              "model_evaluation_started": False,
              "scope": config["scope"]}
    (output / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--system", choices=("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = (prepare(args.manifest.resolve()) if args.prepare else
              generate(args.manifest.resolve(), args.system, args.out.resolve()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
