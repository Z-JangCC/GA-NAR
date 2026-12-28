"""Fresh state-first Kuramoto holdout for the three-bank DeepONet cohort."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_kuramoto_aligned_v29 import COHORT_LOCK, CONFIG as TRAIN_CONFIG, manifest_path

CONFIG = ROOT / "configs/gypj_e06_kuramoto_aligned_holdout_v29.json"
LOCK = ROOT / "configs/gypj_e06_kuramoto_aligned_holdout_locked_v29.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_ALIGNED_HOLDOUT_V29"
STATUS = "LOCKED_GYPJ_KURAMOTO_ALIGNED_HOLDOUT_UNEVALUATED"


def hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def prior_labels():
    result = []
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 63:
                result.append(file)
    return result


def prepare():
    if LOCK.exists() or OUTPUT.exists():
        raise FileExistsError("Kuramoto aligned holdout lock/output exists")
    cfg, cohort = json.loads(CONFIG.read_text()), json.loads(COHORT_LOCK.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (cfg["status"] != "LOCKED_BEFORE_KURAMOTO_ALIGNED_TRAINING_OUTCOMES" or
            cfg["model_evaluation_started"] or cfg["test_or_holdout_used_for_selection"] or
            cohort["status"] != "LOCKED_GYPJ_KURAMOTO_DEEPONET_ALIGNED_ALL_BANKS_V29" or
            cohort["config_sha256"] != sha(TRAIN_CONFIG) or
            len(cohort["bank_records"]) != 3):
        raise ValueError("Kuramoto aligned training/holdout source differs")
    report = {"status": STATUS, "config": cfg,
              "source_hashes": {"config": sha(CONFIG), "cohort": sha(COHORT_LOCK),
                                "dataset": sha(dataset), "generator": sha(Path(__file__)),
                                **{f"bank_{bank}": sha(manifest_path(bank))
                                   for bank in (101, 202, 303)}},
              "prior_labels": [{"path": str(file.relative_to(ROOT)), "sha256": sha(file)}
                               for file in prior_labels()],
              "model_evaluation_started": False,
              "test_or_holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def generate():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    lock, cfg = json.loads(LOCK.read_text()), json.loads(CONFIG.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (lock["status"] != STATUS or lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["cohort"] != sha(COHORT_LOCK) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            lock["source_hashes"]["generator"] != sha(Path(__file__)) or
            any(lock["source_hashes"][f"bank_{bank}"] != sha(manifest_path(bank))
                for bank in (101, 202, 303)) or
            any(sha(ROOT / prior["path"]) != prior["sha256"]
                for prior in lock["prior_labels"])):
        raise ValueError("Kuramoto aligned holdout lock changed")
    physical = make_system("kuramoto64")
    rng = np.random.default_rng(cfg["seed"])
    z = rng.uniform(-.3, .3, (cfg["count"], 63))
    q = np.asarray([physical.parameter_from_state(state) for state in z])
    residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                           math.sqrt(physical.state_dimension)
                           for state, parameter in zip(z, q)])
    if (q.shape != (len(z), 63) or not np.isfinite(q).all() or
            residual.max() > cfg["physical_label_residual_max"]):
        raise ValueError("Kuramoto aligned holdout physical quality failed")
    unique = hashes(q)
    if len(unique) != len(q):
        raise ValueError("Kuramoto holdout has duplicate inputs")
    overlaps = {name: len(unique & hashes(raw["q"][raw[name].astype(int)]))
                for name in ("train", "val", "test")}
    for index, prior in enumerate(lock["prior_labels"]):
        with np.load(ROOT / prior["path"], allow_pickle=False) as saved:
            overlaps[f"prior_{index}"] = len(unique & hashes(saved["q"]))
    if any(overlaps.values()):
        raise ValueError(f"Kuramoto holdout input overlap: {overlaps}")
    OUTPUT.mkdir(parents=True)
    labels = OUTPUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "GYPJ_KURAMOTO_ALIGNED_PHYSICAL_LABELS_VERIFIED_UNEVALUATED",
              "count": len(q), "seed": cfg["seed"],
              "max_physical_label_residual": float(residual.max()),
              "exact_input_overlaps": overlaps,
              "labels_sha256": sha(labels), "manifest_sha256": sha(LOCK),
              "model_evaluation_started": False}
    (OUTPUT / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    result = prepare() if args.prepare else generate()
    print(json.dumps({key: result[key] for key in
                      ("status", "count", "max_physical_label_residual") if key in result}, indent=2))


if __name__ == "__main__":
    main()
