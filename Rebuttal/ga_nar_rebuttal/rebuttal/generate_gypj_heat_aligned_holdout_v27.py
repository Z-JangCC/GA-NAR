"""Fresh disjoint nonlinear-Heat solver holdout for the three-bank FNO cohort."""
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
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_heat_aligned_v27 import COHORT_LOCK, CONFIG as TRAIN_CONFIG, manifest_path

CONFIG = ROOT / "configs/gypj_e06_heat_aligned_holdout_v27.json"
LOCK = ROOT / "configs/gypj_e06_heat_aligned_holdout_locked_v27.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_ALIGNED_HOLDOUT_V27"
STATUS = "LOCKED_GYPJ_HEAT_FNO_ALIGNED_HOLDOUT_UNEVALUATED"


def hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def prior_labels():
    result = []
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 16:
                result.append(file)
    return result


def prepare():
    if LOCK.exists() or OUTPUT.exists():
        raise FileExistsError("Heat aligned holdout lock/output exists")
    config, cohort = json.loads(CONFIG.read_text()), json.loads(COHORT_LOCK.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("nonlinear_heat_fem")
    if (config["status"] != "LOCKED_BEFORE_HEAT_FNO_ALIGNED_RANDOM_TRAINING_OUTCOMES" or
            config["model_evaluation_started"] or config["test_or_holdout_used_for_selection"] or
            cohort["status"] != "LOCKED_GYPJ_HEAT_FNO_ALIGNED_ALL_BANKS_V27" or
            cohort["config_sha256"] != sha(TRAIN_CONFIG) or
            len(cohort["bank_records"]) != 3):
        raise ValueError("Heat aligned training/holdout source differs")
    old = prior_labels()
    report = {"status": STATUS, "config": config,
              "source_hashes": {"config": sha(CONFIG), "cohort": sha(COHORT_LOCK),
                                "dataset": sha(dataset), "generator": sha(Path(__file__)),
                                **{f"bank_{bank}": sha(manifest_path(bank))
                                   for bank in (101, 202, 303)}},
              "prior_labels": [{"path": str(file.relative_to(ROOT)), "sha256": sha(file)}
                               for file in old],
              "test_or_holdout_used_for_selection": False,
              "model_evaluation_started": False}
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def generate():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    lock = json.loads(LOCK.read_text())
    config = json.loads(CONFIG.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("nonlinear_heat_fem")
    if (lock["status"] != STATUS or lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["cohort"] != sha(COHORT_LOCK) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            lock["source_hashes"]["generator"] != sha(Path(__file__)) or
            any(lock["source_hashes"][f"bank_{bank}"] != sha(manifest_path(bank))
                for bank in (101, 202, 303)) or
            any(sha(ROOT / prior["path"]) != prior["sha256"] for prior in lock["prior_labels"])):
        raise ValueError("Heat aligned holdout lock changed")
    rng = np.random.default_rng(config["seed"])
    q = rng.uniform(-1, 1, (config["count"], 16))
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        z = np.concatenate(list(pool.map(
            _generate_chunk,
            [("nonlinear_heat_fem", part) for part in np.array_split(q, config["workers"])])))
    physical = make_system("nonlinear_heat_fem")
    residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                           math.sqrt(physical.state_dimension)
                           for state, parameter in zip(z, q)])
    if (z.shape != (len(q), physical.state_dimension) or
            not np.isfinite(z).all() or residual.max() > config["physical_label_residual_max"]):
        raise ValueError("Heat aligned holdout physical quality failed")
    unique = hashes(q)
    if len(unique) != len(q):
        raise ValueError("Heat holdout has duplicate input")
    overlap = {name: len(unique & hashes(raw["q"][raw[name].astype(int)]))
               for name in ("train", "val", "test")}
    for index, prior in enumerate(lock["prior_labels"]):
        with np.load(ROOT / prior["path"], allow_pickle=False) as saved:
            overlap[f"prior_{index}"] = len(unique & hashes(saved["q"]))
    if any(overlap.values()):
        raise ValueError(f"Heat holdout input overlap: {overlap}")
    OUTPUT.mkdir(parents=True)
    labels = OUTPUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "GYPJ_HEAT_ALIGNED_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED",
              "count": len(q), "seed": config["seed"],
              "max_physical_label_residual": float(residual.max()),
              "exact_input_overlaps": overlap,
              "labels_sha256": sha(labels), "manifest_sha256": sha(LOCK),
              "model_evaluation_started": False}
    (OUTPUT / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    args = parser.parse_args()
    report = prepare() if args.prepare else generate()
    print(json.dumps({key: report[key] for key in
                      ("status", "count", "max_physical_label_residual") if key in report}, indent=2))


if __name__ == "__main__":
    main()
