"""Replay the fixed 90-epoch label controls and compare actual stage times."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.ablation import GenericAblation


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    workspace, root, config_path, output = (path.resolve() for path in
                                          (workspace, root, config_path, output))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_V21_TOTAL_STAGE_TIME_LABELS_V1" or
            config["seeds"] != [0, 1, 2] or config["epochs"] != 90 or
            config["test_used_for_selection"] or config["paper_faithful_result"]):
        raise ValueError("Total-stage-time label protocol changed")
    label_path, quality_path, comparator_path = (root / config[key] for key in
                                                  ("labels", "label_quality", "geometry_comparator"))
    quality = json.loads(quality_path.read_text())
    comparator = json.loads(comparator_path.read_text())
    if (quality["source_sha256"]["labels"] != sha(label_path) or
            quality["label_count"] != 80000 or
            comparator["geometry_mse_wins"] != 0):
        raise ValueError("V21 labels or geometry comparator changed")
    dataset_path = workspace / config["source_release"] / "data_store/processed/ieee118_acpf/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z, test = (dataset[key] for key in ("q", "z", "test"))
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
        z_mean, z_scale = dataset["z_mean"], dataset["z_scale"]
    x_test = ((q[test] - q_mean) / q_scale).astype(np.float32)
    y_test = ((z[test] - z_mean) / z_scale).astype(np.float32)
    physics = make_system("ieee118_acpf")
    rows = []
    for seed in config["seeds"]:
        folder = (root / "rebuttal_runs/ABOK_Q3_V21_TOTAL_STAGE_TIME_LABELS_V1/runs/"
                  "ieee118_acpf/capacity_warm_nplus" / str(seed))
        metrics_path, checkpoint_path, vectors_path = (folder / filename for filename in
                                                       ("metrics.json", "checkpoint.pt", "predictions_test.npz"))
        metrics = json.loads(metrics_path.read_text())
        if (metrics["protocol"] != config["protocol_id"] or
                metrics["seed"] != seed or metrics["extra_label_count"] != 80000 or
                metrics["dataset_sha256"] != sha(dataset_path) or
                metrics["extra_labels_sha256"] != sha(label_path) or
                metrics["label_quality_audit_sha256"] != sha(quality_path) or
                metrics["geometry_sha256"] is not None or
                metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                metrics["vectors_sha256"] != sha(vectors_path) or
                metrics["test_used_for_selection"]):
            raise ValueError(f"90-epoch provenance differs for seed {seed}")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        warm_path = (workspace / config["source_release"] / "ganar_lw_independent/results/"
                     "ieee118_acpf/pm_relu" / str(seed) / "checkpoint.pt")
        warm = torch.load(warm_path, map_location="cpu", weights_only=False)["state_dict"]
        if not all(torch.equal(state["anchor." + key].cpu(),
                               value.to(state["anchor." + key].dtype).cpu())
                   for key, value in warm.items()):
            raise ValueError(f"Frozen PM anchor changed for seed {seed}")
        model = GenericAblation(q.shape[1], z.shape[1], np.eye(q.shape[1]),
                                "relu", mode="capacity", correction_width=1113)
        model.anchor_only = True
        model.load_state_dict(state, strict=True)
        model.double().eval()
        with np.load(vectors_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["test_index"], test):
                raise ValueError(f"Test split changed for seed {seed}")
            predicted = saved["prediction_std"].astype(np.float64)
            physical = saved["physical_prediction"].astype(np.float64)
        with torch.no_grad():
            replay = np.concatenate([model(torch.as_tensor(x_test[start:start + 256],
                                                            dtype=torch.float64)).numpy()
                                     for start in range(0, len(test), 256)])
        if not np.allclose(replay, predicted, rtol=0, atol=1e-10):
            raise ValueError(f"Checkpoint prediction differs for seed {seed}")
        mse = float(np.mean((predicted - y_test) ** 2))
        residual = statistics.mean(float(np.linalg.norm(physics.residual(state, forcing)) /
                                         math.sqrt(physics.state_dimension))
                                   for state, forcing in zip(physical, q[test]))
        if (not np.isclose(mse, metrics["standardized_test_mse"], rtol=1e-9, atol=1e-12) or
                not np.isclose(residual, metrics["physical_residual_mean"], rtol=1e-9, atol=1e-12)):
            raise ValueError(f"Test metrics differ for seed {seed}")
        geometry = next(row for row in comparator["pairs"] if row["seed"] == seed)
        rows.append({"seed": seed, "label_mse": mse, "label_residual": residual,
                     "geometry_mse": geometry["geometry_mse"],
                     "geometry_residual": geometry["geometry_residual"],
                     "label_training_wall_sec": metrics["training_wall_sec"],
                     "label_total_stage_sec": quality["label_wall_sec"] + metrics["training_wall_sec"],
                     "label_best_epoch": metrics["best_epoch"],
                     "checkpoint_sha256": sha(checkpoint_path),
                     "metrics_sha256": sha(metrics_path),
                     "vectors_sha256": sha(vectors_path)})
    label_stage = statistics.mean(row["label_total_stage_sec"] for row in rows)
    geometry_stage = comparator["geometry_plus_training_sec"]
    report = {"status": "PASS_V21_90_EPOCH_LABEL_CHECKPOINT_REPLAY_EXPLORATORY",
              "rows": rows,
              "geometry_mse_wins": sum(row["geometry_mse"] < row["label_mse"] for row in rows),
              "geometry_residual_wins": sum(row["geometry_residual"] < row["label_residual"] for row in rows),
              "geometry_mse_mean": statistics.mean(row["geometry_mse"] for row in rows),
              "label_mse_mean": statistics.mean(row["label_mse"] for row in rows),
              "geometry_residual_mean": statistics.mean(row["geometry_residual"] for row in rows),
              "label_residual_mean": statistics.mean(row["label_residual"] for row in rows),
              "geometry_total_stage_sec": geometry_stage,
              "label_total_stage_sec": label_stage,
              "relative_stage_time_gap": abs(label_stage - geometry_stage) / geometry_stage,
              "time_matched_within_five_percent": abs(label_stage - geometry_stage) / geometry_stage <= .05,
              "post_prior_outcome": True, "test_used_for_selection": False,
              "paper_faithful_result": False,
              "source_sha256": {"config": sha(config_path), "labels": sha(label_path),
                                "quality": sha(quality_path), "comparator": sha(comparator_path),
                                "code": sha(Path(__file__))},
              "claim_boundary": "Post-prior-outcome wall-time control with a 90-epoch cap chosen from runtime, not test accuracy. Geometry is the V21 projector-only legacy arm; this is not a full active-method claim."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace, args.root, args.config, args.out)
    print(json.dumps({key: result[key] for key in
                      ("status", "geometry_mse_wins", "geometry_residual_wins",
                       "geometry_mse_mean", "label_mse_mean", "geometry_total_stage_sec",
                       "label_total_stage_sec", "time_matched_within_five_percent")}, indent=2))


if __name__ == "__main__":
    main()
