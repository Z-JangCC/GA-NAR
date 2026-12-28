"""Compare sequential dense and sparse Kuramoto training at fixed settings."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from rebuttal.run_abok_q3_kuramoto_symmetric_calibration import sha


def run(root: Path, workspace: Path, output: Path, report: Path) -> dict:
    root, workspace, output, report = (p.resolve() for p in
                                       (root, workspace, output, report))
    torch.set_num_threads(1)
    dense_config = root / "configs/abok_q3_kuramoto_sequential_time_v1.json"
    sparse_config = root / "configs/abok_q3_kuramoto_sparse_physics_v1.json"
    dense_lock = json.loads(dense_config.read_text())
    sparse_lock = json.loads(sparse_config.read_text())
    if (dense_lock["train_seeds"] != [0, 1, 2] or
            sparse_lock["train_seeds"] != [0, 1, 2] or
            (dense_lock["gamma_init"], dense_lock["physics_weight"],
             dense_lock["learning_rate"]) != (-1.0, 1.0, 0.001) or
            (sparse_lock["gamma_init"], sparse_lock["physics_weight"],
             sparse_lock["learning_rate"]) != (-1.0, 1.0, 0.001)):
        raise ValueError("Sequential timing locks differ")
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    test = raw["test"].astype(int)
    x = ((raw["q"][test] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"][test] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    system = make_system("kuramoto64")
    rows = []
    for seed in (0, 1, 2):
        row = {"seed": seed}
        for label, protocol, sparse in (("dense", dense_lock["protocol_id"], False),
                                        ("sparse", sparse_lock["protocol_id"], True)):
            folder = root / "rebuttal_runs" / protocol / "kuramoto64/legacy_n" / str(seed)
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            vectors = folder / "predictions_test.npz"
            if (metrics["protocol"] != protocol or metrics["seed"] != seed or
                    metrics["variant"] != "legacy_n" or
                    metrics.get("sparse_physics", False) != sparse or
                    metrics["gamma_init"] != -1.0 or
                    metrics["physics_weight"] != 1.0 or
                    metrics["learning_rate"] != 0.001 or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["geometry_sha256"] != sha(geometry_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["vectors_sha256"] != sha(vectors) or
                    metrics["test_used_for_selection"]):
                raise ValueError(f"Timing source differs: {label}/{seed}")
            model = LayerwiseGANAR(63, 63, projector, activation="relu",
                                   gamma_init=-1.0, anchor_features=False)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    model(torch.as_tensor(x[start:start + 256],
                                          dtype=torch.float64)).numpy()
                    for start in range(0, len(x), 256)])
            mse = float(np.mean((prediction - y) ** 2))
            physical = prediction * raw["z_scale"] + raw["z_mean"]
            residual = statistics.mean(float(np.linalg.norm(
                system.residual(state, q)) / math.sqrt(system.state_dimension))
                for state, q in zip(physical, raw["q"][test]))
            if (not math.isclose(mse, metrics["standardized_test_mse"],
                                 rel_tol=1e-8, abs_tol=1e-10) or
                    not math.isclose(residual, metrics["physical_residual_mean"],
                                     rel_tol=1e-8, abs_tol=1e-10)):
                raise ValueError(f"Timing checkpoint differs: {label}/{seed}")
            row[f"{label}_train_sec"] = metrics["training_wall_sec"]
            row[f"{label}_mse"] = mse
            row[f"{label}_residual"] = residual
            row[f"{label}_checkpoint_sha256"] = sha(checkpoint)
        rows.append(row)
    dense_mean = statistics.mean(row["dense_train_sec"] for row in rows)
    sparse_mean = statistics.mean(row["sparse_train_sec"] for row in rows)
    result = {"status": "PASS_SIX_KURAMOTO_SEQUENTIAL_TIMING_CHECKPOINT_REPLAYS",
              "rows": rows,
              "dense_train_sec_mean": dense_mean,
              "sparse_train_sec_mean": sparse_mean,
              "dense_stage_sec": 180.62760666757822 + dense_mean,
              "sparse_stage_sec": 180.62760666757822 + sparse_mean,
              "original_label_stage_sec": 211.18,
              "test_used_for_selection": False,
              "eligible_for_original_q3_table": False,
              "source_sha256": {"dense_config": sha(dense_config),
                                "sparse_config": sha(sparse_config),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "code": sha(Path(__file__))}}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join([
        "# ABok Q3 Kuramoto: sequential training-time replay", "",
        "The fixed gamma -1, physics-weight-1 geometry model was retrained",
        "one seed at a time on the same device. Dense and edge-list physics",
        "losses are algebraically and gradient equivalent. Checkpoints were",
        "independently replayed on the original test split.", "",
        "| Seed | Dense train s | Sparse train s | Dense/Sparse residual |",
        "|---|---:|---:|---:|",
        *["| " + " | ".join((str(row["seed"]),
            f"{row['dense_train_sec']:.2f}", f"{row['sparse_train_sec']:.2f}",
            f"{row['dense_residual']:.7f}/{row['sparse_residual']:.7f}")) + " |"
          for row in rows], "",
        f"Mean stage G dense/sparse versus L: {result['dense_stage_sec']:.2f}/"
        f"{result['sparse_stage_sec']:.2f} versus {result['original_label_stage_sec']:.2f} s.",
        "The sparse implementation is slower on this graph and hardware.",
        "Both geometry implementations add physics evaluations during training;",
        "neither is the original Q3 protocol.", ""]))
    result["source_sha256"]["report"] = sha(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "workspace", "out", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.workspace, args.out, args.report)
    print(json.dumps({"status": result["status"],
                      "dense_stage_sec": result["dense_stage_sec"],
                      "sparse_stage_sec": result["sparse_stage_sec"]}))


if __name__ == "__main__":
    main()
