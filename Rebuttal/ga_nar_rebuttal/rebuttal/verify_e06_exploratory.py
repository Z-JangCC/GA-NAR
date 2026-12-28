"""Verify the exploratory E06 comparator matrix and aggregate descriptive MSE."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
METHODS = ("pm_relu", "generic_geometry_relu", "ganar_relu")
SEEDS = (0, 1, 2)
STATUS = "PASS_27_EXPLORATORY_E06_RELEASE_COMPARATORS"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    summary = json.loads((root / "summary.json").read_text())
    expected = {(system, method, seed) for system in SYSTEMS
                for method in METHODS for seed in SEEDS}
    actual = {(row["system"], row["method"], int(row["seed"])) for row in summary["results"]}
    if (summary["status"] != "EXPLORATORY_E06_RELEASE_PROTOCOL_NOT_PAPER_CLAIM" or
            actual != expected or summary["failed"] != 0 or
            summary["test_used_for_selection"] or summary["paper_faithful_result"]):
        raise ValueError("E06 exploratory launcher summary is incomplete")
    rows, aggregates = [], {}
    for system, method, seed in sorted(expected):
        record = next(item for item in summary["results"]
                      if item["system"] == system and item["method"] == method and
                      int(item["seed"]) == seed)
        metrics_path = Path(record["metrics"])
        metrics = json.loads(metrics_path.read_text())
        checkpoint = metrics_path.with_name("checkpoint.pt")
        if (metrics["protocol"] != "ganar-lw-independent-v1" or
                metrics["system"] != system or metrics["model"] != method or
                int(metrics["seed"]) != seed or metrics["status"] != "completed" or
                not checkpoint.is_file() or metrics["mse_std"] < 0 or
                metrics.get("data_manifest", {}).get("system") != system):
            raise ValueError(f"invalid E06 metric artifact: {metrics_path}")
        row = {"system": system, "method": method, "seed": seed,
               "mse_std": float(metrics["mse_std"]),
               "parameter_count": int(metrics["parameter_count"]),
               "total_parameter_count": int(metrics["total_parameter_count"]),
               "training_wall_sec": float(metrics["wall_time"]),
               "metrics_sha256": sha(metrics_path),
               "checkpoint_sha256": sha(checkpoint)}
        rows.append(row)
        aggregates.setdefault((system, method), []).append(row["mse_std"])
    summary_rows = []
    for (system, method), values in sorted(aggregates.items()):
        summary_rows.append({"system": system, "method": method,
                             "mse_mean": statistics.mean(values),
                             "mse_sample_sd": statistics.stdev(values),
                             "seed_count": len(values),
                             "parameter_counts": sorted({row["parameter_count"] for row in rows
                                                          if row["system"] == system and row["method"] == method})})
    result = {"status": STATUS, "jobs": len(rows), "systems": len(SYSTEMS),
              "methods": list(METHODS), "seeds": list(SEEDS),
              "release_protocol": "ganar-lw-independent-v1",
              "test_used_for_selection": False, "paper_faithful_result": False,
              "model_training_started": True,
              "claim_boundary": "Descriptive release-protocol comparator replay. Geometry, supervision and model paths are not certified as the submitted paper method; no SOTA or final GA-NAR claim.",
              "rows": rows, "summary_rows": summary_rows,
              "launcher_summary_sha256": sha(root / "summary.json")}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({key: report[key] for key in
                      ("status", "jobs", "systems", "methods", "seeds", "paper_faithful_result")}, indent=2))


if __name__ == "__main__":
    main()
