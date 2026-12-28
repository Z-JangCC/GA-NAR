"""Strict checkpoint and physics replay for the Kuramoto Q3 third-system arm."""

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
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    workspace, root, config_path, output = (path.resolve() for path in
                                            (workspace, root, config_path, output))
    config = json.loads(config_path.read_text())
    run_dir = root / "rebuttal_runs/ABOK_Q3_KURAMOTO_EQUAL_WALL_V1"
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text())
    pilot_path = root / config["cost_pilot"]
    pilot = json.loads(pilot_path.read_text())
    quality_path = root / config["label_quality"]
    quality = json.loads(quality_path.read_text())
    label_path = root / config["labels"]
    expected = {(variant, seed) for variant in
                (config["geometry_variant"], config["label_variant"])
                for seed in config["train_seeds"]}
    if (summary["status"] != "COMPLETE" or summary["jobs"] != 6 or
            summary["failures"] or summary["source_sha256"]["config"] != sha(config_path) or
            summary["source_sha256"]["labels"] != sha(label_path) or
            summary["source_sha256"]["quality"] != sha(quality_path) or
            {(row["variant"], row["seed"]) for row in summary["results"]} != expected or
            quality["source_sha256"]["labels"] != sha(label_path) or
            quality["label_count"] != config["label_count"] or
            quality["max_physical_residual"] > 1e-8 or
            quality["original_split_overlaps"] or
            quality["duplicate_count"] or
            not pilot["center_match_archived"] or
            pilot["geometry_status"] != "resolved" or
            config["test_used_for_selection"]):
        raise ValueError("Kuramoto cost comparison provenance incomplete")
    release = workspace / config["source_release"]
    dataset_path = release / "data_store/processed/kuramoto64/dataset.npz"
    geometry_path = release / "data_store/geometry/kuramoto64/geometry.json"
    geometry = json.loads(geometry_path.read_text())
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z = dataset["q"], dataset["z"]
        train, test = dataset["train"].astype(int), dataset["test"].astype(int)
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
        z_mean, z_scale = dataset["z_mean"], dataset["z_scale"]
    x_test = ((q[test] - q_mean) / q_scale).astype(np.float32)
    y_test = ((z[test] - z_mean) / z_scale).astype(np.float32)
    physics = make_system("kuramoto64")
    rows = []
    for variant, seed in sorted(expected):
        folder = run_dir / "runs/kuramoto64" / variant / str(seed)
        metric_path, checkpoint_path, vectors_path = (folder / name for name in
                                                      ("metrics.json", "checkpoint.pt",
                                                       "predictions_test.npz"))
        metric = json.loads(metric_path.read_text())
        warm_path = (release / "ganar_lw_independent/results/kuramoto64/pm_relu" /
                     str(seed) / "checkpoint.pt")
        expected_count = 0 if variant == config["geometry_variant"] else config["label_count"]
        if (metric["protocol"] != config["protocol_id"] or
                metric["system"] != "kuramoto64" or metric["seed"] != seed or
                metric["variant"] != variant or
                metric["extra_label_count"] != expected_count or
                metric["train_count"] != len(train) + expected_count or
                metric["dataset_sha256"] != sha(dataset_path) or
                metric["extra_labels_sha256"] != sha(label_path) or
                metric["label_quality_audit_sha256"] != sha(quality_path) or
                metric["geometry_sha256"] != (sha(geometry_path) if expected_count == 0 else None) or
                metric["checkpoint_sha256"] != sha(checkpoint_path) or
                metric["vectors_sha256"] != sha(vectors_path) or
                metric["test_used_for_selection"] or metric["paper_faithful_result"] or
                (expected_count and metric["best_epoch"] != 0)):
            raise ValueError(f"Kuramoto model metadata differs: {variant}/{seed}")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        warm = torch.load(warm_path, map_location="cpu", weights_only=False)["state_dict"]
        if variant == config["geometry_variant"]:
            model = LayerwiseGANAR(q.shape[1], z.shape[1],
                                   np.asarray(geometry["projector"]),
                                   activation="relu", gamma_init=-8.0,
                                   anchor_features=False)
            model.anchor_only = True
        else:
            model = GenericAblation(q.shape[1], z.shape[1], np.eye(q.shape[1]),
                                    "relu", mode="capacity", correction_width=1887)
        model.load_state_dict(state, strict=True)
        if not all(torch.equal(state["anchor." + key].cpu(),
                               value.to(state["anchor." + key].dtype).cpu())
                   for key, value in warm.items()):
            raise ValueError(f"Kuramoto PM anchor differs: {variant}/{seed}")
        model.double().eval()
        with np.load(vectors_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["test_index"], test):
                raise ValueError("Kuramoto test split differs")
            prediction = saved["prediction_std"].astype(np.float64)
            physical = saved["physical_prediction"].astype(np.float64)
        with torch.no_grad():
            replay = np.concatenate([model(torch.as_tensor(x_test[start:start + 256],
                                                             dtype=torch.float64)).numpy()
                                     for start in range(0, len(test), 256)])
        if not np.allclose(replay, prediction, atol=1e-10, rtol=0):
            raise ValueError(f"Kuramoto checkpoint replay differs: {variant}/{seed}")
        mse = float(np.mean((prediction - y_test) ** 2))
        residual = statistics.mean(float(np.linalg.norm(physics.residual(state, forcing)) /
                                         math.sqrt(physics.state_dimension))
                                   for state, forcing in zip(physical, q[test]))
        if (not np.isclose(mse, metric["standardized_test_mse"], atol=1e-12, rtol=1e-9) or
                not np.isclose(residual, metric["physical_residual_mean"], atol=1e-12, rtol=1e-9)):
            raise ValueError(f"Kuramoto physical metrics differ: {variant}/{seed}")
        rows.append({"variant": variant, "seed": seed, "mse": mse,
                     "physical_residual": residual,
                     "training_wall_sec": metric["training_wall_sec"],
                     "trainable_parameters": metric["trainable_parameters"],
                     "checkpoint_sha256": sha(checkpoint_path),
                     "warm_checkpoint_sha256": sha(warm_path)})
    pairs = []
    for seed in config["train_seeds"]:
        geometry_row = next(row for row in rows if row["variant"] == config["geometry_variant"]
                            and row["seed"] == seed)
        label_row = next(row for row in rows if row["variant"] == config["label_variant"]
                         and row["seed"] == seed)
        gap = (abs(geometry_row["trainable_parameters"] - label_row["trainable_parameters"]) /
               geometry_row["trainable_parameters"])
        if (gap > config["trainable_capacity_gap_limit"] or
                geometry_row["warm_checkpoint_sha256"] != label_row["warm_checkpoint_sha256"]):
            raise ValueError(f"Kuramoto capacity or warm checkpoint differs: {seed}")
        pairs.append({"seed": seed, "geometry_mse": geometry_row["mse"],
                      "labels_mse": label_row["mse"],
                      "geometry_residual": geometry_row["physical_residual"],
                      "labels_residual": label_row["physical_residual"],
                      "relative_capacity_gap": gap})
    geometry_rows = [row for row in rows if row["variant"] == config["geometry_variant"]]
    label_rows = [row for row in rows if row["variant"] == config["label_variant"]]
    result = {"status": "PASS_KURAMOTO_EQUAL_WALL_SIX_CHECKPOINT_REPLAYS_EXPLORATORY",
              "pairs": pairs,
              "geometry_mse_mean": statistics.mean(row["geometry_mse"] for row in pairs),
              "labels_mse_mean": statistics.mean(row["labels_mse"] for row in pairs),
              "geometry_residual_mean": statistics.mean(row["geometry_residual"] for row in pairs),
              "labels_residual_mean": statistics.mean(row["labels_residual"] for row in pairs),
              "geometry_construction_wall_sec": pilot["geometry_construction_wall_sec"],
              "labels_generation_wall_sec": quality["generation_wall_sec"],
              "labels_serialization_wall_sec": quality["serialization_wall_sec"],
              "geometry_plus_training_sec": pilot["geometry_construction_wall_sec"] +
                  statistics.mean(row["training_wall_sec"] for row in geometry_rows),
              "labels_plus_training_sec": quality["generation_wall_sec"] +
                  statistics.mean(row["training_wall_sec"] for row in label_rows),
              "labels_plus_serialization_and_training_sec": quality["generation_wall_sec"] +
                  quality["serialization_wall_sec"] +
                  statistics.mean(row["training_wall_sec"] for row in label_rows),
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "source_sha256": {"config": sha(config_path), "summary": sha(summary_path),
                                "pilot": sha(pilot_path), "quality": sha(quality_path),
                                "labels": sha(label_path), "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path), "code": sha(Path(__file__))},
              "claim_boundary": config["scope"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.workspace, args.root, args.config, args.out)
    print(json.dumps({key: value for key, value in result.items()
                      if key in ("status", "geometry_mse_mean", "labels_mse_mean",
                                 "geometry_residual_mean", "labels_residual_mean",
                                 "geometry_construction_wall_sec", "labels_generation_wall_sec",
                                 "geometry_plus_training_sec", "labels_plus_training_sec")}, indent=2))


if __name__ == "__main__":
    main()
