"""Fresh state-first Kuramoto physical holdout for the frozen-backbone plugin."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.generate_gypj_kuramoto_aligned_holdout_v29 import hashes, prior_labels
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_kuramoto_frozen_v31 import LOCK as TRAIN_LOCK

CONFIG = ROOT / "configs/gypj_e06_kuramoto_frozen_holdout_v31.json"
LOCK = ROOT / "configs/gypj_e06_kuramoto_frozen_holdout_locked_v31.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_FROZEN_HOLDOUT_V31"
STATUS = "LOCKED_GYPJ_KURAMOTO_FROZEN_HOLDOUT_UNEVALUATED"


def prepare():
    if LOCK.exists() or OUTPUT.exists():
        raise FileExistsError("Kuramoto frozen holdout already locked")
    cfg, training = json.loads(CONFIG.read_text()), json.loads(TRAIN_LOCK.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (cfg["status"] != "LOCKED_BEFORE_KURAMOTO_FROZEN_ADAPTER_TRAINING_OUTCOMES" or
            cfg["model_evaluation_started"] or cfg["test_or_holdout_used_for_selection"] or
            training["status"] != "LOCKED_GYPJ_KURAMOTO_FROZEN_STRONG_BACKBONE_V31" or
            len(training["jobs"]) != 9):
        raise ValueError("V31 holdout/training source differs")
    report = {"status": STATUS, "config": cfg,
              "source_hashes": {"config": sha(CONFIG), "training": sha(TRAIN_LOCK),
                                "dataset": sha(dataset), "generator": sha(Path(__file__))},
              "prior_labels": [{"path": str(file.relative_to(ROOT)), "sha256": sha(file)}
                               for file in prior_labels()],
              "test_or_holdout_used_for_selection": False,
              "model_evaluation_started": False}
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def generate():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    lock, cfg = json.loads(LOCK.read_text()), json.loads(CONFIG.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (lock["status"] != STATUS or lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["training"] != sha(TRAIN_LOCK) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            lock["source_hashes"]["generator"] != sha(Path(__file__)) or
            any(sha(ROOT / item["path"]) != item["sha256"] for item in lock["prior_labels"])):
        raise ValueError("V31 holdout source changed")
    physical = make_system("kuramoto64")
    rng = np.random.default_rng(cfg["seed"])
    z = rng.uniform(-.3, .3, (cfg["count"], 63))
    q = np.asarray([physical.parameter_from_state(state) for state in z])
    residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                           math.sqrt(physical.state_dimension)
                           for state, parameter in zip(z, q)])
    if (q.shape != (len(z), 63) or not np.isfinite(q).all() or
            residual.max() > cfg["physical_label_residual_max"]):
        raise ValueError("V31 physical holdout quality failed")
    unique = hashes(q)
    if len(unique) != len(q):
        raise ValueError("V31 duplicate physical inputs")
    overlaps = {name: len(unique & hashes(raw["q"][raw[name].astype(int)]))
                for name in ("train", "val", "test")}
    for index, item in enumerate(lock["prior_labels"]):
        with np.load(ROOT / item["path"], allow_pickle=False) as saved:
            overlaps[f"prior_{index}"] = len(unique & hashes(saved["q"]))
    if any(overlaps.values()):
        raise ValueError(f"V31 holdout overlaps old input: {overlaps}")
    OUTPUT.mkdir(parents=True)
    labels = OUTPUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    result = {"status": "GYPJ_KURAMOTO_FROZEN_PHYSICAL_LABELS_VERIFIED_UNEVALUATED",
              "count": len(q), "seed": cfg["seed"],
              "max_physical_label_residual": float(residual.max()),
              "exact_input_overlaps": overlaps,
              "labels_sha256": sha(labels), "manifest_sha256": sha(LOCK),
              "model_evaluation_started": False}
    (OUTPUT / "label_quality.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    result = prepare() if args.prepare else generate()
    print(json.dumps({key: result[key] for key in
                      ("status", "count", "max_physical_label_residual") if key in result}, indent=2))


if __name__ == "__main__":
    main()
