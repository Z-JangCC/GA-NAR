"""Verify candidate reruns under the validation-only development lock."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "nonlinear_heat_fem")
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root: Path, development: Path, output: Path) -> dict:
    root, development, output = root.resolve(), development.resolve(), output.resolve()
    lock = json.loads(development.read_text())
    selected = {row["system"]: row["selected"] for row in lock["systems"]}
    rows = []
    for system in SYSTEMS:
        expected_scale = selected[system]["adapter_scale"]
        for seed in SEEDS:
            metrics_path = root / system / "candidate_n" / str(seed) / "metrics.json"
            metrics = json.loads(metrics_path.read_text())
            checkpoint = metrics_path.with_name("checkpoint.pt")
            vectors = metrics_path.with_name("predictions_test.npz")
            if (metrics["variant"] != "candidate_n" or metrics["system"] != system or
                    int(metrics["seed"]) != seed or metrics["adapter_scale"] != expected_scale or
                    metrics["test_used_for_selection"] or metrics["paper_faithful_result"] or
                    not checkpoint.is_file() or not vectors.is_file()):
                raise ValueError(f"locked candidate mismatch: {metrics_path}")
            rows.append({"system": system, "seed": seed,
                         "adapter_scale": expected_scale,
                         "best_val": metrics["best_val"],
                         "standardized_test_mse": metrics["standardized_test_mse"],
                         "physical_residual_mean": metrics["physical_residual_mean"],
                         "metrics_sha256": sha(metrics_path),
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vectors)})
    report = {"status": "PASS_LOCKED_CANDIDATE_RERUNS_VALIDATION_ONLY",
              "systems": list(SYSTEMS), "seeds": list(SEEDS), "rows": rows,
              "development_manifest_sha256": sha(development),
              "test_used_for_selection": False, "paper_faithful_result": False,
              "claim_boundary": "Candidate reruns follow validation-only development lock; geometry supervision and G1/G2 remain uncertified."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.development, args.out)
    print(json.dumps({key: report[key] for key in
                      ("status", "systems", "seeds", "test_used_for_selection",
                       "paper_faithful_result")}, indent=2))


if __name__ == "__main__":
    main()
