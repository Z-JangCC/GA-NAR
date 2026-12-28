"""Lock candidate hyperparameters using validation metrics only."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "nonlinear_heat_fem")
SCALES = (0.01, 0.03, 0.1, 0.3)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    candidates = []
    for system in SYSTEMS:
        rows = []
        for scale in SCALES:
            tag = str(scale).replace(".", "p")
            path = root / ("E05_HYPERPARAM_SWEEP_V2/scale_" + tag) / system / "candidate_n" / "0" / "metrics.json"
            metrics = json.loads(path.read_text())
            rows.append({"adapter_scale": scale, "best_val": metrics["best_val"],
                         "metrics_sha256": sha(path), "path": str(path)})
        selected = min(rows, key=lambda row: row["best_val"])
        candidates.append({"system": system, "selected": selected, "candidates": rows})
    report = {"status": "LOCKED_DEVELOPMENT_HYPERPARAMETERS_VALIDATION_ONLY",
              "selection_metric": "best validation prediction MSE",
              "test_used_for_selection": False, "systems": candidates,
              "claim_boundary": "Development lock only; this does not certify G1/G2 or paper-faithful geometry supervision."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = lock(args.root, args.out)
    print(json.dumps({"status": report["status"], "selected": [row["selected"] for row in report["systems"]]}, indent=2))


if __name__ == "__main__":
    main()
