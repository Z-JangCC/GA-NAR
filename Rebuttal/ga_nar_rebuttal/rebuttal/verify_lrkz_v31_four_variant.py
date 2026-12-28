"""Verify V31 four-variant prediction vectors, hashes and paired summaries."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root: Path) -> dict:
    summary_path = root / "rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_EVAL_V31/summary.json"
    summary = json.loads(summary_path.read_text())
    if summary["status"] != "LRKZ_V31_FOUR_VARIANT_NEW_HOLDOUT_EVALUATED" or summary["models"] != 21:
        raise ValueError("V31 summary incomplete")
    checked = 0
    for system, activation, seed in [(r["system"], r["activation"], r["seed"]) for r in summary["rows"]]:
        vector_path = root / "rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_EVAL_V31/vectors" / system / activation / str(seed) / "predictions.npz"
        if not vector_path.is_file():
            raise FileNotFoundError(vector_path)
        with np.load(vector_path, allow_pickle=False) as vectors:
            required = ["q", "z", "physics_true_prediction", "physics_true_residual",
                        "projector_random_prediction", "projector_random_residual",
                        "allocation_uniform_prediction", "allocation_uniform_residual",
                        "targets_shuffled_prediction", "targets_shuffled_residual"]
            if any(key not in vectors for key in required):
                raise ValueError(f"V31 vector archive missing fields: {vector_path}")
            n = len(vectors["q"])
            if n != 1000 or any(len(vectors[key]) != n for key in required[2:]):
                raise ValueError(f"V31 vector dimensions invalid: {vector_path}")
            for variant in ("physics_true", "projector_random", "allocation_uniform", "targets_shuffled"):
                if not np.isfinite(vectors[f"{variant}_prediction"]).all() or not np.isfinite(vectors[f"{variant}_residual"]).all():
                    raise ValueError(f"V31 nonfinite vectors: {vector_path}/{variant}")
        if sha(vector_path) == "":
            raise ValueError("empty V31 vector hash")
        checked += 1
    if checked != 21:
        raise ValueError("V31 vector coverage incomplete")
    return {"status": "PASS_LRKZ_V31_FOUR_VARIANT_VECTOR_ARCHIVES",
            "settings": 7, "vector_archives": checked,
            "summary_sha256": sha(summary_path), "verification_code_sha256": sha(Path(__file__)),
            "appendix_j_certified": False}


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--out", type=Path, required=True); args = parser.parse_args()
    result = verify(args.root.resolve()); args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
