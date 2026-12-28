"""Independent Kuramoto labels matching the historical state-first protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.run_e06_same_backbone import ROOT, SOURCE, sha


CONFIG = ROOT / "configs/gypj_e06_same_backbone_kuramoto_holdout_v1.json"
DATASET = SOURCE / "data_store/processed/kuramoto64/dataset.npz"
TRAIN_MANIFEST = ROOT / "configs/gypj_e06_same_backbone_kuramoto_locked_v1.json"


def hashes(rows: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def prepare(manifest_path: Path):
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    config = json.loads(CONFIG.read_text())
    if config["model_evaluation_started"] or config["test_or_holdout_used_for_selection"]:
        raise ValueError("holdout lock permits leakage")
    manifest = {"status": "LOCKED_KURAMOTO_PHYSICAL_HOLDOUT_UNEVALUATED",
                "count": config["count"], "sampler_seed": config["sampler_seed"],
                "source_hashes": {"config": sha(CONFIG), "dataset": sha(DATASET),
                                  "training_manifest": sha(TRAIN_MANIFEST),
                                  "generator": sha(Path(__file__))},
                "model_evaluation_started": False,
                "test_or_holdout_used_for_selection": False}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def generate(manifest_path: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(CONFIG.read_text())
    manifest = json.loads(manifest_path.read_text())
    if (manifest["source_hashes"]["config"] != sha(CONFIG) or
            manifest["source_hashes"]["dataset"] != sha(DATASET) or
            manifest["source_hashes"]["training_manifest"] != sha(TRAIN_MANIFEST) or
            manifest["source_hashes"]["generator"] != sha(Path(__file__))):
        raise ValueError("source changed after holdout lock")
    physical = make_system("kuramoto64")
    z = np.random.default_rng(config["sampler_seed"]).uniform(-.3, .3,
                                                              (config["count"], 63))
    q = np.asarray([physical.parameter_from_state(state) for state in z])
    new = hashes(q)
    if len(new) != len(q):
        raise ValueError("duplicate Kuramoto parameters")
    with np.load(DATASET, allow_pickle=False) as dataset:
        old = dataset["q"]
        overlaps = {name: len(new & hashes(old[dataset[name].astype(int)]))
                    for name in ("train", "val", "test")}
    if any(overlaps.values()):
        raise ValueError("new physical inputs overlap old splits")
    residuals = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                            math.sqrt(physical.state_dimension)
                            for state, parameter in zip(z, q)])
    if residuals.max() > config["physical_label_residual_max"]:
        raise ValueError("Kuramoto physical labels fail the residual limit")
    output.mkdir(parents=True)
    labels = output / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "KURAMOTO_PHYSICAL_LABELS_VERIFIED_MODEL_UNEVALUATED",
              "count": len(q), "sampler_seed": config["sampler_seed"],
              "exact_input_overlaps": overlaps,
              "max_physical_label_residual": float(residuals.max()),
              "manifest_sha256": sha(manifest_path), "labels_sha256": sha(labels),
              "model_evaluation_started": False,
              "claim_boundary": config["claim_boundary"]}
    (output / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = (prepare(args.manifest.resolve()) if args.prepare else
              generate(args.manifest.resolve(), args.out.resolve()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
