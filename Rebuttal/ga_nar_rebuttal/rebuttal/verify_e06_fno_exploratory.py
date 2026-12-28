"""Verify the same-release exploratory Heat FNO baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    rows = []
    for seed in (0, 1, 2):
        metrics_path = root / "nonlinear_heat_fem/fno" / str(seed) / "metrics.json"
        metrics = json.loads(metrics_path.read_text())
        checkpoint = metrics_path.with_name("checkpoint.pt")
        vectors = metrics_path.with_name("predictions_test.npz")
        if (metrics["status"] != "EXPLORATORY_E06_FNO_RELEASE_PROTOCOL_NOT_PAPER_CLAIM" or
                metrics["system"] != "nonlinear_heat_fem" or metrics["model"] != "fno" or
                int(metrics["seed"]) != seed or metrics["test_used_for_selection"] or
                metrics["paper_faithful_result"] or not checkpoint.is_file() or
                not vectors.is_file() or metrics["additional_physics_calls"] != 0):
            raise ValueError(f"invalid FNO artifact: {metrics_path}")
        rows.append({"seed": seed, "standardized_test_mse": metrics["standardized_test_mse"],
                     "physical_residual_mean": metrics["physical_residual_mean"],
                     "physical_residual_sample_sd": metrics["physical_residual_sample_sd"],
                     "best_val": metrics["best_val"], "training_wall_sec": metrics["training_wall_sec"],
                     "real_scalar_parameter_count": metrics["real_scalar_parameter_count"],
                     "metrics_sha256": sha(metrics_path), "checkpoint_sha256": sha(checkpoint),
                     "vectors_sha256": sha(vectors)})
    report = {"status": "PASS_3_EXPLORATORY_E06_FNO_RELEASE_BASELINES",
              "jobs": len(rows), "system": "nonlinear_heat_fem", "seeds": [0, 1, 2],
              "same_release_protocol": True, "paper_faithful_result": False,
              "test_used_for_selection": False, "additional_physics_calls": 0,
              "real_scalar_parameter_count": rows[0]["real_scalar_parameter_count"],
              "mse_mean": statistics.mean(row["standardized_test_mse"] for row in rows),
              "mse_sample_sd": statistics.stdev(row["standardized_test_mse"] for row in rows),
              "residual_mean": statistics.mean(row["physical_residual_mean"] for row in rows),
              "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in rows),
              "rows": rows,
              "claim_boundary": "Heat-only same-release FNO comparator; not a three-system fair baseline and not a paper-faithful GA-NAR ranking."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({key: report[key] for key in
                      ("status", "jobs", "system", "seeds", "paper_faithful_result",
                       "mse_mean", "residual_mean")}, indent=2))


if __name__ == "__main__":
    main()
