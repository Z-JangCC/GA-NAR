"""Independent Heat solver labels locked before the V28 validation-scale scan."""
from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.generate_gypj_heat_aligned_holdout_v27 import hashes, prior_labels
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_heat_scale_v28 import LOCK as SCALE_LOCK

CONFIG = ROOT / "configs/gypj_e06_heat_scale_holdout_v28.json"
LOCK = ROOT / "configs/gypj_e06_heat_scale_holdout_locked_v28.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_SCALE_HOLDOUT_V28"
STATUS = "LOCKED_GYPJ_HEAT_SCALE_HOLDOUT_V28_UNEVALUATED"


def prepare():
    if LOCK.exists() or OUTPUT.exists():
        raise FileExistsError("V28 Heat scale holdout already exists")
    cfg, scale_lock = json.loads(CONFIG.read_text()), json.loads(SCALE_LOCK.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("nonlinear_heat_fem")
    if (cfg["status"] != "LOCKED_AFTER_V27_OUTCOME_BEFORE_SCALE_SCAN" or
            cfg["model_evaluation_started"] or cfg["test_or_holdout_used_for_selection"] or
            scale_lock["status"] != "LOCKED_GYPJ_HEAT_FNO_SCALE_V28_UNSCANNED"):
        raise ValueError("V28 holdout/scale source differs")
    report = {"status": STATUS, "config": cfg,
              "source_hashes": {"config": sha(CONFIG), "scale_lock": sha(SCALE_LOCK),
                                "dataset": sha(dataset), "generator": sha(Path(__file__))},
              "prior_labels": [{"path": str(file.relative_to(ROOT)), "sha256": sha(file)}
                               for file in prior_labels()],
              "model_evaluation_started": False,
              "test_or_holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def generate():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    manifest = json.loads(LOCK.read_text())
    cfg = json.loads(CONFIG.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("nonlinear_heat_fem")
    if (manifest["status"] != STATUS or
            manifest["source_hashes"]["config"] != sha(CONFIG) or
            manifest["source_hashes"]["scale_lock"] != sha(SCALE_LOCK) or
            manifest["source_hashes"]["dataset"] != sha(dataset) or
            manifest["source_hashes"]["generator"] != sha(Path(__file__)) or
            any(sha(ROOT / item["path"]) != item["sha256"]
                for item in manifest["prior_labels"])):
        raise ValueError("V28 Heat holdout source changed")
    rng = np.random.default_rng(cfg["seed"])
    q = rng.uniform(-1, 1, (cfg["count"], 16))
    with ProcessPoolExecutor(max_workers=cfg["workers"]) as pool:
        z = np.concatenate(list(pool.map(
            _generate_chunk,
            [("nonlinear_heat_fem", part) for part in np.array_split(q, cfg["workers"])])))
    physical = make_system("nonlinear_heat_fem")
    residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                           math.sqrt(physical.state_dimension)
                           for state, parameter in zip(z, q)])
    if (z.shape != (len(q), physical.state_dimension) or
            not np.isfinite(z).all() or residual.max() > cfg["physical_label_residual_max"]):
        raise ValueError("V28 Heat holdout physical quality failed")
    new = hashes(q)
    if len(new) != len(q):
        raise ValueError("V28 Heat holdout duplicates inputs")
    overlaps = {name: len(new & hashes(raw["q"][raw[name].astype(int)]))
                for name in ("train", "val", "test")}
    for index, item in enumerate(manifest["prior_labels"]):
        with np.load(ROOT / item["path"], allow_pickle=False) as saved:
            overlaps[f"prior_{index}"] = len(new & hashes(saved["q"]))
    if any(overlaps.values()):
        raise ValueError(f"V28 Heat holdout overlaps previous input: {overlaps}")
    OUTPUT.mkdir(parents=True)
    labels = OUTPUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "GYPJ_HEAT_SCALE_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED",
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
