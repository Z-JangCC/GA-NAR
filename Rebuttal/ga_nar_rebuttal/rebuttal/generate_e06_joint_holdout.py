"""Generate new physical holdouts fixed before joint operator outcomes."""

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
from rebuttal.run_e06_joint_operator import ROOT, SOURCE, SYSTEMS, sha


CONFIG = ROOT / "configs/gypj_e06_joint_holdout_v1.json"
TRAIN_LOCK = ROOT / "configs/gypj_e06_joint_operator_locked_v1.json"


def dataset(system):
    return (ROOT / "data_store/processed/ieee118_acpf_v2/dataset.npz"
            if system == "ieee118_acpf" else
            SOURCE / "data_store/processed" / system / "dataset.npz")


def hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def prepare(path: Path):
    if path.exists():
        raise FileExistsError(path)
    config = json.loads(CONFIG.read_text())
    if config["model_evaluation_started"] or config["test_or_holdout_used_for_selection"]:
        raise ValueError("holdout protocol allows outcome-based selection")
    assets = {"config": CONFIG, "training_lock": TRAIN_LOCK,
              "generator": Path(__file__),
              "physics_code": ROOT.parents[1] / "ganar/data/dataset.py"}
    for system in SYSTEMS:
        assets[f"{system}:dataset"] = dataset(system)
        assets[f"{system}:previous_iid"] = (ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_HOLDOUT_V1"
                                            / system / "labels.npz")
        assets[f"{system}:previous_stress"] = (ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_STRESS_V1"
                                               / system / "labels.npz")
    manifest = {"status": "LOCKED_JOINT_OPERATOR_HOLDOUT_UNEVALUATED",
                "systems": config["systems"], "workers": config["workers"],
                "physical_label_residual_max": config["physical_label_residual_max"],
                "source_hashes": {key: sha(path) for key, path in assets.items()},
                "test_or_holdout_used_for_selection": False,
                "model_evaluation_started": False,
                "scope": config["scope"]}
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def generate(lock: Path, system: str, output: Path):
    if output.exists():
        raise FileExistsError(output)
    manifest = json.loads(lock.read_text())
    config = json.loads(CONFIG.read_text())
    if (system not in SYSTEMS or manifest["source_hashes"]["config"] != sha(CONFIG) or
            manifest["source_hashes"]["training_lock"] != sha(TRAIN_LOCK) or
            manifest["source_hashes"]["generator"] != sha(Path(__file__))):
        raise ValueError("joint holdout lock changed")
    spec = config["systems"][system]
    physical = make_system(system)
    rng = np.random.default_rng(spec["seed"])
    if system == "ieee118_acpf":
        scale = rng.uniform(.85, 1.15, (spec["count"], 1))
        q = scale * (1 + rng.uniform(-.05, .05, (spec["count"], 99)))
    elif system == "kuramoto64":
        z = rng.uniform(-.3, .3, (spec["count"], 63))
        q = np.asarray([physical.parameter_from_state(state) for state in z])
    else:
        q = rng.uniform(-1, 1, (spec["count"], 16))
    if system != "kuramoto64":
        with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
            z = np.concatenate(list(pool.map(_generate_chunk,
                                         [(system, part) for part in
                                          np.array_split(q, config["workers"])])))
    if z.shape != (len(q), physical.state_dimension) or not np.isfinite(z).all():
        raise ValueError("physical labels are incomplete")
    residuals = np.asarray([
        np.linalg.norm(physical.residual(state, parameter)) /
        math.sqrt(physical.state_dimension)
        for state, parameter in zip(z, q)])
    if residuals.max() > config["physical_label_residual_max"]:
        raise ValueError("physical labels fail residual quality")
    new = hashes(q)
    if len(new) != len(q):
        raise ValueError("duplicate holdout parameters")
    with np.load(dataset(system), allow_pickle=False) as data:
        overlaps = {name: len(new & hashes(data["q"][data[name].astype(int)]))
                    for name in ("train", "val", "test")}
    for key, relative in (("previous_iid", "E06_GYPJ_SAME_BACKBONE_HOLDOUT_V1"),
                          ("previous_stress", "E06_GYPJ_SAME_BACKBONE_STRESS_V1")):
        previous = ROOT / "rebuttal_runs" / relative / system / "labels.npz"
        if manifest["source_hashes"][f"{system}:{key}"] != sha(previous):
            raise ValueError("previous holdout changed")
        with np.load(previous, allow_pickle=False) as data:
            overlaps[key] = len(new & hashes(data["q"]))
    if any(overlaps.values()):
        raise ValueError(f"joint holdout overlaps source data: {overlaps}")
    output.mkdir(parents=True)
    labels = output / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "JOINT_OPERATOR_REAL_PHYSICAL_LABELS_VERIFIED_UNEVALUATED",
              "system": system, "count": len(q), "seed": spec["seed"],
              "max_physical_label_residual": float(residuals.max()),
              "exact_input_overlaps": overlaps,
              "labels_sha256": sha(labels), "manifest_sha256": sha(lock),
              "model_evaluation_started": False,
              "scope": config["scope"]}
    (output / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = (prepare(args.manifest.resolve()) if args.prepare else
              generate(args.manifest.resolve(), args.system, args.out.resolve()))
    print(json.dumps({key: result[key] for key in
                      ("status", "systems", "system", "count", "max_physical_label_residual")
                      if key in result}, indent=2))


if __name__ == "__main__":
    main()
