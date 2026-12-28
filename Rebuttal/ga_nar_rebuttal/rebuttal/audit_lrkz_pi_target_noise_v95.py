"""Estimate split-half reliability of the existing train-only allocation banks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rebuttal.run_lrkz_equal_search_v65 import source_paths


def allocation(raw: np.ndarray, rank: int, dimension: int,
               dominant: slice, complement: slice) -> np.ndarray:
    first = rank * raw[:, dominant].mean(axis=(1, 2))
    second = (dimension - rank) * raw[:, complement].mean(axis=(1, 2))
    return first / (first + second)


def audit(workspace: Path, root: Path, output: Path) -> dict:
    source = json.loads((root / "configs/lrkz_equal_search_v65.json").read_text())
    rows = []
    for system in source["systems"]:
        _, target_path, _ = source_paths(workspace, root, source, system)
        with np.load(target_path, allow_pickle=False) as bank:
            projector = bank["projectors"][0]
            target = bank["pi"][0, :, 0]
            if system == "ieee118_acpf":
                config = json.loads((root / "configs/lrkz_ieee_revised_gate_v34.json").read_text())
                source_bank = root / config["source_allocation_bank"]
                with np.load(source_bank, allow_pickle=False) as local:
                    raw = local["raw_scores"]
            else:
                raw = bank["raw_scores"][0]
        dimension = projector.shape[0]
        rank = round(float(np.trace(projector)))
        if raw.shape[1] != 8 or raw.shape[0] != len(target):
            raise ValueError(f"raw allocation source mismatch: {system}")
        left = allocation(raw, rank, dimension, slice(0, 2), slice(4, 6))
        right = allocation(raw, rank, dimension, slice(2, 4), slice(6, 8))
        full = allocation(raw, rank, dimension, slice(0, 4), slice(4, 8))
        hutch_left = allocation(raw[:, :, :raw.shape[2] // 2], rank, dimension,
                                slice(0, 4), slice(4, 8))
        hutch_right = allocation(raw[:, :, raw.shape[2] // 2:], rank, dimension,
                                 slice(0, 4), slice(4, 8))
        if not np.allclose(full, target, atol=1e-10, rtol=0):
            raise ValueError(f"full allocation target does not replay: {system}")
        rows.append({"system": system, "rank": rank, "centers": len(target),
                     "directions_per_branch": 4,
                     "target_mean": float(target.mean()),
                     "between_center_sd": float(target.std(ddof=1)),
                     "split_half_correlation": float(np.corrcoef(left, right)[0, 1]),
                     "split_half_rmse": float(np.mean((left - right) ** 2) ** .5),
                     "hutch_split_correlation": float(np.corrcoef(
                         hutch_left, hutch_right)[0, 1]),
                     "hutch_split_rmse": float(np.mean(
                         (hutch_left - hutch_right) ** 2) ** .5),
                     "left_sd": float(left.std(ddof=1)),
                     "right_sd": float(right.std(ddof=1))})
    result = {"status": "LRKZ_V95_TRAIN_ONLY_PI_TARGET_SPLIT_HALF_RELIABILITY",
              "rows": rows, "test_inputs_or_targets_used": False}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.workspace.resolve(), args.root.resolve(), args.out.resolve())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
