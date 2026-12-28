"""Verify the E03 exploratory matrix under the validation-only scale lock."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


SYSTEMS = (("ieee118_acpf", "relu", 0.01),
           ("kuramoto64", "relu", 0.1),
           ("nonlinear_heat_fem", "softplus", 0.1))
VARIANTS = ("physics_true", "projector_random", "allocation_uniform")
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root: Path, development: Path, output: Path) -> dict:
    root, development, output = root.resolve(), development.resolve(), output.resolve()
    lock = json.loads(development.read_text())
    selected = {row["system"]: row["selected"]["adapter_scale"] for row in lock["systems"]}
    rows = []
    for system, activation, scale in SYSTEMS:
        for variant in VARIANTS:
            for seed in SEEDS:
                metrics_path = root / system / activation / variant / str(seed) / "metrics.json"
                metrics = json.loads(metrics_path.read_text())
                checkpoint = metrics_path.with_name("checkpoint.pt")
                vectors = metrics_path.with_name("predictions_test.npz")
                if (metrics["experiment_id"] != "E03_LOCKED_DEVELOPMENT" or
                        metrics["system"] != system or metrics["variant"] != variant or
                        int(metrics["seed"]) != seed or metrics["gate_status"] != "EXPLORATORY_GATE_FAILED_NOT_PAPER_CLAIM" or
                        metrics["test_used_for_selection"] or metrics["scientific_performance_result"] or
                        metrics["projector_sha256"] == "" or not checkpoint.is_file() or not vectors.is_file()):
                    raise ValueError(f"invalid E03 locked artifact: {metrics_path}")
                rows.append({"system": system, "activation": activation, "variant": variant,
                             "seed": seed, "adapter_scale": scale,
                             "standardized_test_mse": metrics["standardized_test_mse"],
                             "best_val_loss": metrics["best_val_loss"],
                             "metrics_sha256": sha(metrics_path),
                             "checkpoint_sha256": sha(checkpoint),
                             "vectors_sha256": sha(vectors)})
    report = {"status": "PASS_27_E03_LOCKED_DEVELOPMENT_EXPLORATORY",
              "jobs": len(rows), "systems": [row[0] for row in SYSTEMS],
              "variants": list(VARIANTS), "seeds": list(SEEDS), "rows": rows,
              "development_manifest_sha256": sha(development),
              "test_used_for_selection": False, "scientific_performance_result": False,
              "paper_faithful_result": False,
              "claim_boundary": "Exploratory E03 matrix under validation-only development scales; G1/G2/Appendix J remain uncertified."}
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
                      ("status", "jobs", "variants", "seeds", "paper_faithful_result")}, indent=2))


if __name__ == "__main__":
    main()
