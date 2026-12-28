"""Verify the original 18-cell legacy MSE claim separately from Q4 attribution."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(path: Path) -> dict:
    rows = list(csv.DictReader(path.open(newline="")))
    if len(rows) != 18:
        raise ValueError(f"expected 18 main cells, got {len(rows)}")
    for row in rows:
        if int(row["paired_mse_win_count"]) != 3:
            raise ValueError(f"legacy MSE claim not 3/3 for {row['system']}/{row['activation']}")
        if not float(row["ganar_mse_mean"]) < float(row["baseline_mse_mean"]):
            raise ValueError("legacy mean MSE is not lower")
    return {
        "status": "PASS_LRKZ_ORIGINAL_LEGACY_18_CELL_MSE_SUPERIORITY",
        "cells": len(rows),
        "all_mean_mse_wins": True,
        "all_three_seed_mse_wins": True,
        "source_sha256": sha(path),
        "claim_boundary": "This verifies the original archived legacy performance claim. It does not establish physical-descriptor causality, layer-wise mechanism fidelity, or Appendix J certification.",
        "cells": [{"system": r["system"], "activation": r["activation"],
                   "baseline_mse": float(r["baseline_mse_mean"]),
                   "ganar_mse": float(r["ganar_mse_mean"]),
                   "paired_mse_win_count": int(r["paired_mse_win_count"])} for r in rows],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.source.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "cells": len(result["cells"])}, indent=2))


if __name__ == "__main__":
    main()
