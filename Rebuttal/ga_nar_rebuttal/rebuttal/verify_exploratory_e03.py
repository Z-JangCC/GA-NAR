"""Verify the completed exploratory E03 multi-GPU matrix artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


EXPECTED = {(system, activation, variant, seed)
            for system, activation in (("ieee118_acpf", "relu"),
                                       ("kuramoto64", "relu"),
                                       ("nonlinear_heat_fem", "softplus"))
            for variant in ("physics_true", "projector_random", "allocation_uniform")
            for seed in (0, 1, 2)}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    summary_path = root / "multigpu_summary.json"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "E03_EXPLORATORY_MULTIGPU_MATRIX_FINISHED" or
            summary["jobs_expected"] != 27 or summary["jobs_finished"] != 27 or
            summary["jobs_passed_process"] != 27 or summary["jobs_failed_process"] != 0 or
            summary["gate_status"] != "EXPLORATORY_GATE_FAILED_NOT_PAPER_CLAIM"):
        raise ValueError("E03 multi-GPU scheduler summary is incomplete")
    rows = []
    for metrics_path in sorted(root.rglob("metrics.json")):
        metrics = json.loads(metrics_path.read_text())
        key = (metrics["system"], metrics["activation"], metrics["variant"], metrics["seed"])
        if key not in EXPECTED:
            raise ValueError(f"unexpected E03 exploratory job: {key}")
        run_dir = metrics_path.parent
        checkpoint = run_dir / "checkpoint.pt"
        vectors = run_dir / "predictions_test.npz"
        artifact = json.loads((run_dir / "artifact_manifest.json").read_text())
        if (metrics["gate_status"] != "EXPLORATORY_GATE_FAILED_NOT_PAPER_CLAIM" or
                metrics["scientific_performance_result"] is not False or
                metrics["test_used_for_selection"] is not False or
                metrics["rho_pi_supervision_used"] is not False or
                metrics["geometry_gate_certified"] is not False or
                artifact["checkpoint_sha256"] != sha(checkpoint) or
                artifact["vectors_sha256"] != sha(vectors) or
                metrics["checkpoint_sha256"] != sha(checkpoint) or
                metrics["vectors_sha256"] != sha(vectors) or
                artifact["dataset_sha256"] != metrics["dataset_sha256"] or
                artifact["geometry_sha256"] != metrics["geometry_sha256"] or
                not np.isfinite(metrics["standardized_test_mse"])):
            raise ValueError(f"invalid E03 exploratory artifact: {metrics_path}")
        with np.load(vectors, allow_pickle=False) as data:
            test_ids = data["test_index"]
            prediction = data["prediction_std"]
        if (len(test_ids) != metrics["test_count"] or
                prediction.shape[0] != metrics["test_count"] or
                not np.isfinite(prediction).all() or
                hashlib.sha256(np.ascontiguousarray(test_ids).view(np.uint8)).hexdigest() != metrics["test_ids_sha256"]):
            raise ValueError(f"invalid E03 exploratory test vectors: {vectors}")
        rows.append({"system": metrics["system"], "activation": metrics["activation"],
                     "variant": metrics["variant"], "seed": metrics["seed"],
                     "mse": metrics["standardized_test_mse"],
                     "checkpoint_sha256": metrics["checkpoint_sha256"],
                     "vectors_sha256": metrics["vectors_sha256"]})
    if {(r["system"], r["activation"], r["variant"], r["seed"]) for r in rows} != EXPECTED:
        raise ValueError("E03 exploratory matrix has missing or duplicate jobs")
    result = {"status": "PASS_27_EXPLORATORY_E03_ARTIFACTS",
              "jobs": len(rows), "summary_sha256": sha(summary_path),
              "systems": 3, "variants": 3, "seeds": 3,
              "gate_status": "EXPLORATORY_GATE_FAILED_NOT_PAPER_CLAIM",
              "scientific_performance_result": False,
              "test_used_for_selection": False,
              "rho_pi_supervision_used": False,
              "geometry_gate_certified": False,
              "rows": rows,
              "scope": "All 27 exploratory representative E03 checkpoints/vectors are hash-verified. This is not a paper-faithful result and does not certify the geometry gate."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.runs / "E03_EXPLORATORY_REPRESENTATIVE", args.out)
    print(json.dumps({key: result[key] for key in (
        "status", "jobs", "gate_status", "scientific_performance_result")}, indent=2))


if __name__ == "__main__":
    main()
