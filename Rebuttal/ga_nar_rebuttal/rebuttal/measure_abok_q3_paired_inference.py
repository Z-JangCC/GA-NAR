"""Measure CPU model-only inference for all three Q3 paired model cohorts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.models.ablation import GenericAblation
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR


GEOMETRY_RUNS = {
    "ieee118_acpf": "ABOK_E05_IEEE_LEGACY_EQUAL_CALLS_V1",
    "nonlinear_heat_fem": "ABOK_E05_HEAT_LEGACY_EQUAL_CALLS_V1",
    "kuramoto64": "ABOK_Q3_KURAMOTO_EQUAL_WALL_V1/runs",
}
LABEL_RUNS = {
    "ieee118_acpf": "ABOK_Q3_WALL_NEAR_CAPACITY_V1",
    "nonlinear_heat_fem": "ABOK_Q3_WALL_NEAR_CAPACITY_V1",
    "kuramoto64": "ABOK_Q3_KURAMOTO_EQUAL_WALL_V1/runs",
}
WIDTHS = {"ieee118_acpf": 1113, "nonlinear_heat_fem": 743, "kuramoto64": 1887}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(workspace: Path, root: Path, output: Path, table: Path) -> dict:
    workspace, root, output, table = (path.resolve() for path in
                                      (workspace, root, output, table))
    torch.set_num_threads(1)
    rows = []
    source = {"code": sha(Path(__file__))}
    for system in GEOMETRY_RUNS:
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        geometry_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry" / system / "geometry.json"
        with np.load(dataset_path, allow_pickle=False) as dataset:
            q, z, test = dataset["q"], dataset["z"], dataset["test"].astype(int)
            x = ((q[test] - dataset["q_mean"]) / dataset["q_scale"]).astype(np.float32)
        projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
        source[f"dataset/{system}"] = sha(dataset_path)
        source[f"geometry/{system}"] = sha(geometry_path)
        activation = "softplus" if system == "nonlinear_heat_fem" else "relu"
        for variant in ("geometry", "extra_labels"):
            experiment = GEOMETRY_RUNS[system] if variant == "geometry" else LABEL_RUNS[system]
            file_variant = "legacy_n" if variant == "geometry" else "capacity_warm_nplus"
            for seed in (0, 1, 2):
                folder = root / "rebuttal_runs" / experiment / system / file_variant / str(seed)
                checkpoint_path, metrics_path = folder / "checkpoint.pt", folder / "metrics.json"
                metrics = json.loads(metrics_path.read_text())
                if (metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                        metrics["dataset_sha256"] != sha(dataset_path) or
                        metrics["test_used_for_selection"]):
                    raise ValueError(f"Q3 inference provenance differs: {system}/{variant}/{seed}")
                if variant == "geometry":
                    model = LayerwiseGANAR(q.shape[1], z.shape[1], projector,
                                           activation=activation, gamma_init=-8.0,
                                           anchor_features=False)
                    model.anchor_only = True
                else:
                    model = GenericAblation(q.shape[1], z.shape[1], np.eye(q.shape[1]),
                                            activation, mode="capacity",
                                            correction_width=WIDTHS[system])
                    model.anchor_only = True
                state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
                model.load_state_dict(state, strict=True)
                model.double().eval()
                inputs = [torch.as_tensor(x[start:start + 256], dtype=torch.float64)
                          for start in range(0, len(x), 256)]
                def predict() -> None:
                    with torch.no_grad():
                        for batch in inputs:
                            model(batch)
                for _ in range(3):
                    predict()
                rounds = []
                for _ in range(10):
                    started = time.perf_counter()
                    predict()
                    rounds.append(time.perf_counter() - started)
                rows.append({"system": system, "variant": variant, "seed": seed,
                             "test_samples": len(test), "warmup_rounds": 3,
                             "timed_rounds": 10, "cpu_threads": 1, "dtype": "float64",
                             "mean_total_sec": statistics.mean(rounds),
                             "sample_sd_total_sec": statistics.stdev(rounds),
                             "seconds_per_sample": statistics.mean(rounds) / len(test),
                             "checkpoint_sha256": sha(checkpoint_path),
                             "metrics_sha256": sha(metrics_path)})
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_system = []
    for system in GEOMETRY_RUNS:
        group = {variant: [row["seconds_per_sample"] for row in rows
                           if row["system"] == system and row["variant"] == variant]
                 for variant in ("geometry", "extra_labels")}
        by_system.append({"system": system,
                          "geometry_seconds_per_sample_mean": statistics.mean(group["geometry"]),
                          "geometry_seconds_per_sample_seed_sd": statistics.stdev(group["geometry"]),
                          "extra_label_seconds_per_sample_mean": statistics.mean(group["extra_labels"]),
                          "extra_label_seconds_per_sample_seed_sd": statistics.stdev(group["extra_labels"])})
    report = {"status": "PASS_Q3_THREE_SYSTEM_PAIRED_MODEL_ONLY_CPU_INFERENCE",
              "rows": rows, "by_system": by_system,
              "source_sha256": {**source, "table": sha(table)},
              "scope": "Same original held-out test inputs, CPU one thread, FP64, batch 256, three warmups and ten timed rounds. Model-only inference excludes loading, solver, JVP and geometry construction. Geometry arm is legacy anchor-only correction, not active Eq. 11 model."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.workspace, args.root, args.out, args.table)
    print(json.dumps({"status": report["status"], "by_system": report["by_system"]}, indent=2))


if __name__ == "__main__":
    main()
