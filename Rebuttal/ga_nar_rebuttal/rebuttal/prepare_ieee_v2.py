"""Prepare train-only constant-coordinate removal for a new IEEE protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PROTOCOL = "REBUTTAL_IEEE_OUTPUT_V2_EXPLORATORY"
RELATIVE_RANGE_THRESHOLD = 1e-12


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def reconstruct_physical_state(reduced: np.ndarray, retained: np.ndarray,
                               removed: np.ndarray, fixed_values: np.ndarray,
                               full_dimension: int) -> np.ndarray:
    values = np.asarray(reduced)
    if values.shape[-1] != len(retained) or len(retained) + len(removed) != full_dimension:
        raise ValueError("reduced state and coordinate manifest do not agree")
    result = np.empty((*values.shape[:-1], full_dimension), dtype=values.dtype)
    result[..., retained] = values
    result[..., removed] = fixed_values
    return result


def decode_standardized_prediction(prediction: np.ndarray, reduced_mean: np.ndarray,
                                   reduced_scale: np.ndarray, retained: np.ndarray,
                                   removed: np.ndarray, fixed_values: np.ndarray,
                                   full_dimension: int) -> np.ndarray:
    physical_reduced = (np.asarray(prediction) * np.asarray(reduced_scale)
                        + np.asarray(reduced_mean))
    return reconstruct_physical_state(physical_reduced, retained, removed,
                                      fixed_values, full_dimension)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    output = args.out.resolve()
    with np.load(source, allow_pickle=False) as original:
        q, z = original["q"], original["z"]
        train, val, test = (original[name].astype(int) for name in ("train", "val", "test"))
        q_mean, q_scale = original["q_mean"], original["q_scale"]
    if len(set(map(int, np.concatenate((train, val, test))))) != len(q):
        raise ValueError("source split is not a disjoint complete partition")
    train_values = z[train]
    train_mean = train_values[0] + (train_values - train_values[0]).mean(axis=0)
    train_range = np.ptp(train_values, axis=0)
    threshold = RELATIVE_RANGE_THRESHOLD * np.maximum(1.0, np.abs(train_mean))
    removed = np.flatnonzero(train_range < threshold)
    retained = np.flatnonzero(train_range >= threshold)
    if not np.array_equal(removed, np.array([121])):
        raise ValueError(f"unexpected train-only constant-coordinate decision: {removed.tolist()}")
    fixed_values = train_mean[removed]
    reduced = z[:, retained]
    reduced_mean = reduced[train].mean(axis=0)
    reduced_std = reduced[train].std(axis=0)
    if np.any(reduced_std <= 0) or not np.isfinite(reduced_std).all():
        raise ValueError("retained coordinates have invalid scale")
    output.mkdir(parents=True, exist_ok=True)
    dataset = output / "dataset.npz"
    np.savez_compressed(dataset, q=q, z=reduced, train=train, val=val, test=test,
                        q_mean=q_mean, q_scale=q_scale,
                        z_mean=reduced_mean, z_scale=reduced_std,
                        retained_output_indices=retained,
                        removed_output_indices=removed,
                        fixed_output_values=fixed_values,
                        original_output_dimension=np.asarray(z.shape[1]))
    reconstructed = reconstruct_physical_state(reduced, retained, removed,
                                               fixed_values, z.shape[1])
    max_reconstruction_error = float(np.max(np.abs(reconstructed - z)))
    metadata = {
        "protocol_id": PROTOCOL,
        "status": "DATA_PREPARED_GEOMETRY_AND_TRAINING_NOT_CERTIFIED",
        "original_dataset": str(source),
        "original_dataset_sha256": sha(source),
        "new_dataset_sha256": sha(dataset),
        "full_output_dimension": z.shape[1], "new_output_dimension": reduced.shape[1],
        "retained_output_indices": retained.tolist(),
        "removed_output_indices": removed.tolist(),
        "fixed_physical_output_values": fixed_values.tolist(),
        "decision_rule": "train physical range < 1e-12 * max(1, abs(train mean))",
        "decision_uses_only_train": True,
        "max_original_state_reconstruction_error": max_reconstruction_error,
        "source_train_count": len(train), "source_val_count": len(val),
        "source_test_count": len(test),
        "original_geometry_reusable": False,
        "original_checkpoint_reusable": False,
        "code_sha256": sha(Path(__file__).resolve()),
        "warning": "Exploratory new protocol; no results or gate status are inherited from old assets",
    }
    (output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps({key: metadata[key] for key in (
        "protocol_id", "status", "full_output_dimension", "new_output_dimension",
        "removed_output_indices", "max_original_state_reconstruction_error",
        "new_dataset_sha256")}, indent=2))


if __name__ == "__main__":
    main()
