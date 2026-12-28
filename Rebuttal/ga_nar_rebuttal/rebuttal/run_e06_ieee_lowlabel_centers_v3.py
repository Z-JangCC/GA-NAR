"""Lock and execute a center-included low-label cohort with the V1 trainer."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np

from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays


CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_locked_v1.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_lowlabel_holdout_locked_v1.json"


def prepare(path: Path):
    if path.exists() or INDICES.exists():
        raise FileExistsError("center-included low-label lock already exists")
    config = json.loads(CONFIG.read_text())
    parent = json.loads(PARENT.read_text())
    raw, _, _, _, _, dataset, geometry, _ = system_arrays("ieee118_acpf")
    with np.load(geometry, allow_pickle=False) as values:
        centers = values["center_indices"].astype(int)
    train = raw["train"].astype(int)
    if (len(centers) != config["geometry_center_count"] or
            not np.isin(centers, train).all() or len(np.unique(centers)) != len(centers)):
        raise ValueError("geometry centers are not unique train IDs")
    remaining = np.setdiff1d(train, centers, assume_unique=False)
    extra = np.random.default_rng(config["additional_train_label_seed"]).choice(
        remaining, config["supervised_train_count"] - len(centers), replace=False)
    subset = np.sort(np.concatenate((centers, extra)))
    if (len(subset) != config["supervised_train_count"] or
            len(np.unique(subset)) != len(subset) or
            np.intersect1d(subset, raw["val"]).size or
            np.intersect1d(subset, raw["test"]).size):
        raise ValueError("invalid center-included train-only subset")
    np.savez_compressed(INDICES, train_indices=subset)
    manifest = copy.deepcopy(parent)
    manifest["status"] = "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3"
    manifest["config"]["epochs"] = config["epochs"]
    manifest["config"]["patience"] = config["patience"]
    manifest["config"]["supervised_subset_seed"] = config["additional_train_label_seed"]
    manifest["config"]["scope"] = config["reason"]
    manifest["source_hashes"]["config"] = sha(CONFIG)
    manifest["source_hashes"]["indices"] = sha(INDICES)
    manifest["parent_manifest_sha256"] = sha(PARENT)
    manifest["holdout_manifest_sha256"] = sha(HOLDOUT)
    manifest["v3_lock_script_sha256"] = sha(Path(__file__))
    manifest["all_geometry_centers_supervised"] = True
    manifest["additional_noncenter_train_labels"] = len(extra)
    manifest["test_or_holdout_used_for_selection"] = False
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train(manifest_path: Path, output: Path, mode: str, seed: int, device: str):
    manifest = json.loads(manifest_path.read_text())
    if (manifest["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            manifest["v3_lock_script_sha256"] != sha(Path(__file__)) or
            manifest["holdout_manifest_sha256"] != sha(HOLDOUT) or
            manifest["source_hashes"]["indices"] != sha(INDICES)):
        raise ValueError("V3 center-included lock changed")
    trainer.CONFIG, trainer.INDICES = CONFIG, INDICES
    return trainer.train(manifest_path, output, mode, seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("original", "physics", "generic"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"],
                          "supervised_train_count": result["config"]["supervised_train_count"],
                          "all_geometry_centers_supervised": result["all_geometry_centers_supervised"]}, indent=2))
    else:
        if args.out is None or args.mode is None or args.seed is None:
            parser.error("--out, --mode and --seed required")
        result = train(args.manifest.resolve(), args.out.resolve(),
                       args.mode, args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse",
                           "best_epoch", "epochs_completed")}, indent=2))


if __name__ == "__main__":
    main()
