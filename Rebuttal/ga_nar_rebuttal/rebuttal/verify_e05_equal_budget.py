"""Verify E05 exploratory training and its measured budget discrepancy."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "nonlinear_heat_fem")
VARIANTS = ("baseline_n", "baseline_nplus", "candidate_n")
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    rebuttal_root = root.parents[1]
    validity_path = rebuttal_root / "audits/e05_label_validity_budget.json"
    validity = json.loads(validity_path.read_text())
    if (validity["status"] != "E05_EXISTING_LABELS_VALID_BUDGET_MISMATCH" or
            not validity["physical_labels_verified"] or
            validity["strict_equal_budget_comparison"]):
        raise ValueError("E05 budget and label quality have not been audited")
    rows = []
    for system in SYSTEMS:
        for variant in VARIANTS:
            for seed in SEEDS:
                metrics_path = root / system / variant / str(seed) / "metrics.json"
                metrics = json.loads(metrics_path.read_text())
                checkpoint = metrics_path.with_name("checkpoint.pt")
                vectors = metrics_path.with_name("predictions_test.npz")
                if (metrics["status"] != "EXPLORATORY_E05_EQUAL_BUDGET_NOT_PAPER_CLAIM" or
                        metrics["system"] != system or metrics["variant"] != variant or
                        int(metrics["seed"]) != seed or metrics["test_used_for_selection"] or
                        metrics["paper_faithful_result"] or not checkpoint.is_file() or
                        not vectors.is_file() or
                        metrics["checkpoint_sha256"] != sha(checkpoint) or
                        metrics["vectors_sha256"] != sha(vectors)):
                    raise ValueError(f"invalid E05 artifact: {metrics_path}")
                rows.append({"system": system, "variant": variant, "seed": seed,
                             "standardized_test_mse": metrics["standardized_test_mse"],
                             "physical_residual_mean": metrics["physical_residual_mean"],
                             "physical_residual_sample_sd": metrics["physical_residual_sample_sd"],
                             "train_count": metrics["train_count"],
                             "extra_label_count": metrics["extra_label_count"],
                             "training_wall_sec": metrics["training_wall_sec"],
                             "metrics_sha256": sha(metrics_path),
                             "checkpoint_sha256": sha(checkpoint),
                             "vectors_sha256": sha(vectors)})
    summaries = []
    for system in SYSTEMS:
        for variant in VARIANTS:
            group = [row for row in rows if row["system"] == system and row["variant"] == variant]
            summaries.append({"system": system, "variant": variant,
                              "mse_mean": statistics.mean(row["standardized_test_mse"] for row in group),
                              "mse_sample_sd": statistics.stdev(row["standardized_test_mse"] for row in group),
                              "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                              "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                              "train_count": sorted({row["train_count"] for row in group}),
                              "extra_label_count": sorted({row["extra_label_count"] for row in group})})
    report = {"status": "PASS_18_EXPLORATORY_E05_COST_MISMATCH_TRAINING",
              "jobs": len(rows), "systems": list(SYSTEMS), "variants": list(VARIANTS),
              "seeds": list(SEEDS), "test_used_for_selection": False,
              "paper_faithful_result": False, "strict_equal_budget_comparison": False,
              "label_validity_budget_sha256": sha(validity_path),
              "summary_rows": summaries, "rows": rows,
              "claim_boundary": "Exploratory fixed-test comparison with real labels. Measured label generation did not match the geometry wall-clock or solver-call budget; no equal-budget or paper-faithful GA-NAR claim."}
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
                      ("status", "jobs", "systems", "variants", "seeds", "paper_faithful_result")}, indent=2))


if __name__ == "__main__":
    main()
