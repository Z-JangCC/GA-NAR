"""Prepare independent train-only E04-R center banks without training models."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SYSTEMS = (("ieee118_acpf", 1024), ("kuramoto64", 512),
           ("nonlinear_heat_fem", 512))
BANK_SEEDS = (101, 202, 303)
STATUS = "BANK_PREP_ONLY_GATE_FAILED_NOT_MODEL_RESULT"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def select(train: np.ndarray, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(train, size=count, replace=False).astype(int))


def build(workspace: Path, output: Path) -> dict:
    workspace, output = workspace.resolve(), output.resolve()
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    records = []
    for system, count in SYSTEMS:
        if system == "ieee118_acpf":
            dataset_path = workspace / "Rebuttal/ga_nar_rebuttal/data_store/processed/ieee118_acpf_v2/dataset.npz"
            geometry_meta = workspace / "Rebuttal/ga_nar_rebuttal/data_store/geometry/ieee118_acpf_v2/geometry.json"
        else:
            dataset_path = release / "data_store/processed" / system / "dataset.npz"
            geometry_meta = release / "data_store/geometry" / system / "geometry.json"
        with np.load(dataset_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
            train, val, test = data["train"].astype(int), data["val"].astype(int), data["test"].astype(int)
            removed = data["removed_output_indices"].astype(int) if "removed_output_indices" in data else np.array([], dtype=int)
            fixed = data["fixed_output_values"] if "fixed_output_values" in data else np.array([], dtype=float)
        train_set, val_set, test_set = set(train.tolist()), set(val.tolist()), set(test.tolist())
        for seed in BANK_SEEDS:
            indices = select(train, count, seed)
            if len(set(indices.tolist())) != count or not set(indices.tolist()).issubset(train_set):
                raise ValueError(f"invalid train-only center bank: {system}/{seed}")
            if set(indices.tolist()) & val_set or set(indices.tolist()) & test_set:
                raise ValueError(f"center leakage detected: {system}/{seed}")
            q_bank = q[indices]
            z_bank = z[indices]
            bank_dir = output / system / str(seed)
            bank_dir.mkdir(parents=True, exist_ok=True)
            bank_path = bank_dir / "bank.npz"
            np.savez_compressed(bank_path, center_indices=indices, centers=q_bank,
                                states_reduced=z_bank, removed_output_indices=removed,
                                fixed_output_values=fixed)
            manifest = {
                "status": STATUS, "experiment_id": "E04_R_EXPLORATORY_BANK_PREP",
                "system": system, "bank_seed": seed, "center_count": count,
                "dataset_sha256": sha(dataset_path), "geometry_meta_sha256": sha(geometry_meta),
                "center_indices_sha256": array_sha(indices), "centers_sha256": array_sha(q_bank),
                "states_reduced_sha256": array_sha(z_bank), "bank_sha256": sha(bank_path),
                "train_count": len(train), "validation_count": len(val), "test_count": len(test),
                "center_indices_train_only": True, "model_training_started": False,
                "mse_result": False, "overlap_result": False,
                "gate_status": STATUS,
            }
            (bank_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            records.append(manifest)
    summary = {"status": STATUS, "experiment_id": "E04_R_EXPLORATORY_BANK_PREP",
               "systems": len(SYSTEMS), "banks_per_system": len(BANK_SEEDS),
               "bank_count": len(records), "bank_seeds": list(BANK_SEEDS),
               "model_training_started": False, "model_level_result": False,
               "records": records}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    summary = build(args.workspace, args.out)
    print(json.dumps({key: summary[key] for key in (
        "status", "systems", "banks_per_system", "bank_count", "bank_seeds",
        "model_training_started")}, indent=2))


if __name__ == "__main__":
    main()
