"""Generate and validate a new IEEE real-solver low-label experiment holdout."""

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
from rebuttal.run_e06_joint_operator import ROOT, sha


CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_holdout_v1.json"
TRAIN_LOCK = ROOT / "configs/gypj_e06_ieee_lowlabel_locked_v1.json"
DATASET = ROOT / "data_store/processed/ieee118_acpf_v2/dataset.npz"
PRIOR = [
    ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_HOLDOUT_V1/ieee118_acpf/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_STRESS_V1/ieee118_acpf/labels.npz",
    ROOT / "rebuttal_runs/E06_GYPJ_JOINT_HOLDOUT_V1/ieee118_acpf/labels.npz",
]


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def prepare(path: Path):
    if path.exists():
        raise FileExistsError(path)
    config = json.loads(CONFIG.read_text())
    if config["model_evaluation_started"] or config["test_or_holdout_used_for_selection"]:
        raise ValueError("holdout protocol permits leakage")
    manifest = {"status": "LOCKED_IEEE_LOWLABEL_PHYSICAL_HOLDOUT_UNEVALUATED",
                "source_hashes": {"config": sha(CONFIG), "training_lock": sha(TRAIN_LOCK),
                                  "dataset": sha(DATASET), "generator": sha(Path(__file__)),
                                  **{f"prior_{i}": sha(file) for i, file in enumerate(PRIOR)}},
                "seed": config["seed"], "count": config["count"],
                "model_evaluation_started": False,
                "test_or_holdout_used_for_selection": False}
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def generate(manifest_path: Path, output: Path):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(CONFIG.read_text())
    manifest = json.loads(manifest_path.read_text())
    sources = {"config": CONFIG, "training_lock": TRAIN_LOCK,
               "dataset": DATASET, "generator": Path(__file__),
               **{f"prior_{i}": file for i, file in enumerate(PRIOR)}}
    if any(sha(file) != manifest["source_hashes"][key] for key, file in sources.items()):
        raise ValueError("holdout source changed after prelock")
    physical = make_system("ieee118_acpf")
    rng = np.random.default_rng(config["seed"])
    scale = rng.uniform(.85, 1.15, (config["count"], 1))
    q = scale * (1 + rng.uniform(-.05, .05, (config["count"], 99)))
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
                                     [("ieee118_acpf", part) for part in
                                      np.array_split(q, config["workers"])])))
    residual = np.asarray([
        np.linalg.norm(physical.residual(state, parameter)) /
        math.sqrt(physical.state_dimension)
        for state, parameter in zip(z, q)])
    if (z.shape != (len(q), 181) or residual.max() > config["physical_label_residual_max"]):
        raise ValueError("new physical labels do not pass solver quality")
    new = row_hashes(q)
    with np.load(DATASET, allow_pickle=False) as data:
        overlap = {name: len(new & row_hashes(data["q"][data[name].astype(int)]))
                   for name in ("train", "val", "test")}
    for index, file in enumerate(PRIOR):
        with np.load(file, allow_pickle=False) as data:
            overlap[f"prior_{index}"] = len(new & row_hashes(data["q"]))
    if len(new) != len(q) or any(overlap.values()):
        raise ValueError("new low-label holdout overlaps prior inputs")
    output.mkdir(parents=True)
    labels = output / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "LOWLABEL_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED",
              "count": len(q), "seed": config["seed"],
              "max_physical_label_residual": float(residual.max()),
              "exact_input_overlaps": overlap,
              "labels_sha256": sha(labels), "manifest_sha256": sha(manifest_path),
              "model_evaluation_started": False}
    (output / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = prepare(args.manifest.resolve()) if args.prepare else generate(args.manifest.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "count", "max_physical_label_residual") if key in result}, indent=2))


if __name__ == "__main__":
    main()
