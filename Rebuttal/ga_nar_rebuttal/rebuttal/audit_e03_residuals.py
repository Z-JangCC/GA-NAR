"""Recompute MSE and physical residuals for both complete exploratory E03 matrices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

from ganar.systems import make_system


COHORTS = {
    "representative": "rebuttal_runs/E03_EXPLORATORY_REPRESENTATIVE",
    "development_locked": "rebuttal_runs/E03_LOCKED_DEVELOPMENT/E03_LOCKED_DEVELOPMENT",
}
SYSTEMS = (("ieee118_acpf", "relu"), ("kuramoto64", "relu"),
           ("nonlinear_heat_fem", "softplus"))
VARIANTS = ("physics_true", "projector_random", "allocation_uniform")
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_data(workspace: Path, system: str) -> tuple[dict[str, np.ndarray], Path]:
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    path = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
            if system == "ieee118_acpf" else
            workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz")
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    return arrays, path


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    workspace = root.parents[1]
    rows = []
    for system, activation in SYSTEMS:
        data, dataset_path = load_data(workspace, system)
        test = data["test"].astype(int)
        target_std = ((data["z"][test] - data["z_mean"]) / data["z_scale"]).astype(np.float32)
        physical_q = data["q"][test]
        system_impl = make_system(system)
        for cohort, relative in COHORTS.items():
            for variant in VARIANTS:
                for seed in SEEDS:
                    run = root / relative / system / activation / variant / str(seed)
                    metrics_path, vectors_path = run / "metrics.json", run / "predictions_test.npz"
                    metrics = json.loads(metrics_path.read_text())
                    if (metrics["dataset_sha256"] != sha(dataset_path) or
                            metrics["system"] != system or metrics["activation"] != activation or
                            metrics["variant"] != variant or int(metrics["seed"]) != seed or
                            metrics["test_used_for_selection"] or metrics["scientific_performance_result"] or
                            metrics["checkpoint_sha256"] != sha(run / "checkpoint.pt") or
                            metrics["vectors_sha256"] != sha(vectors_path)):
                        raise ValueError(f"E03 run is not bound to its sources: {run}")
                    with np.load(vectors_path, allow_pickle=False) as vectors:
                        ids = vectors["test_index"].astype(int)
                        predicted_std = vectors["prediction_std"]
                        predicted = vectors["physical_prediction"]
                        physical_target = vectors["physical_target"]
                    if (not np.array_equal(ids, test) or
                            not np.allclose(physical_target, data["z"][test], rtol=0, atol=1e-10)):
                        raise ValueError(f"E03 test IDs or targets changed: {run}")
                    mse = float(np.mean((predicted_std - target_std) ** 2))
                    if abs(mse - metrics["standardized_test_mse"]) > 1e-10:
                        raise ValueError(f"E03 test MSE differs from saved vectors: {run}")
                    if system == "ieee118_acpf":
                        full = np.empty((len(test), int(data["original_output_dimension"])))
                        full[:, data["retained_output_indices"].astype(int)] = predicted
                        full[:, data["removed_output_indices"].astype(int)] = data["fixed_output_values"]
                        predicted = full
                    residuals = np.array([
                        np.linalg.norm(system_impl.residual(state, qq)) /
                        math.sqrt(system_impl.state_dimension)
                        for state, qq in zip(predicted, physical_q)])
                    if not np.isfinite(residuals).all():
                        raise ValueError(f"E03 physical residual is nonfinite: {run}")
                    rows.append({"cohort": cohort, "system": system,
                                 "activation": activation, "variant": variant,
                                 "seed": seed, "test_count": len(test),
                                 "mse_std": mse,
                                 "residual_mean": float(np.mean(residuals)),
                                 "residual_sample_sd": float(np.std(residuals, ddof=1)),
                                 "metrics_sha256": sha(metrics_path),
                                 "vectors_sha256": sha(vectors_path)})
    summaries, paired = [], []
    for cohort in COHORTS:
        for system, _ in SYSTEMS:
            for variant in VARIANTS:
                group = [row for row in rows if (row["cohort"], row["system"], row["variant"]) ==
                         (cohort, system, variant)]
                summaries.append({"cohort": cohort, "system": system, "variant": variant,
                                  "seed_count": len(group),
                                  "mse_mean": statistics.mean(row["mse_std"] for row in group),
                                  "mse_sample_sd": statistics.stdev(row["mse_std"] for row in group),
                                  "residual_mean": statistics.mean(row["residual_mean"] for row in group),
                                  "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in group)})
            for seed in SEEDS:
                same = {row["variant"]: row for row in rows
                        if (row["cohort"], row["system"], row["seed"]) == (cohort, system, seed)}
                for variant in VARIANTS[1:]:
                    paired.append({"cohort": cohort, "system": system, "seed": seed,
                                   "comparator": variant,
                                   "comparator_minus_true_mse": same[variant]["mse_std"] - same["physics_true"]["mse_std"],
                                   "comparator_minus_true_residual": same[variant]["residual_mean"] - same["physics_true"]["residual_mean"]})
    report = {"status": "E03_TWO_EXPLORATORY_MATRICES_MSE_AND_RESIDUAL_VERIFIED",
              "jobs": len(rows), "cohorts": list(COHORTS),
              "systems": [system for system, _ in SYSTEMS],
              "variants": list(VARIANTS), "seeds": list(SEEDS),
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "rows": rows, "summaries": summaries, "paired_differences": paired,
              "code_sha256": sha(Path(__file__)),
              "scope": "Both complete exploratory E03 matrices receive paired MSE and physical residual evaluation from the same fixed test vectors. Failed geometry gates and absent rho/pi supervision prohibit a paper-faithful attribution claim."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.root, args.out)
    print(json.dumps({"status": report["status"], "jobs": report["jobs"],
                      "summary_rows": len(report["summaries"]),
                      "paired_rows": len(report["paired_differences"])}, indent=2))


if __name__ == "__main__":
    main()
