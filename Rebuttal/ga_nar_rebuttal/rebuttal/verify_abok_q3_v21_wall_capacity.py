"""Strict replay of the V21-cost geometry versus 80k extra-label controls."""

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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(workspace: Path, config_path: Path, root: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    workspace, config_path, root, output = (path.resolve() for path in
                                            (workspace, config_path, root, output))
    config = json.loads(config_path.read_text())
    run_root = root / "rebuttal_runs/ABOK_Q3_V21_WALL_CAPACITY_V1"
    summary_path = run_root / "summary.json"
    summary = json.loads(summary_path.read_text())
    quality_path = root / config["label_quality"]
    quality = json.loads(quality_path.read_text())
    label_path = root / config["labels"]
    gate_path = root / config["v21_gate"]
    gate = json.loads(gate_path.read_text())
    meta_path = run_root / "v21_projector.json"
    meta = json.loads(meta_path.read_text())
    expected = {(variant, seed) for variant in ("legacy_n", "capacity_warm_nplus")
                for seed in config["seeds"]}
    if (summary["status"] != "COMPLETE" or summary["jobs"] != 6 or
            summary["failures"] or summary["source_sha256"]["config"] != sha(config_path) or
            summary["source_sha256"]["labels"] != sha(label_path) or
            summary["source_sha256"]["quality"] != sha(quality_path) or
            summary["source_sha256"]["v21_projector"] != sha(meta_path) or
            {(row["variant"], row["seed"]) for row in summary["results"]} != expected or
            quality["source_sha256"]["labels"] != sha(label_path) or
            quality["label_count"] != 80000 or any(quality["split_and_pool_overlaps"].values()) or
            gate["status"] != "V21_REVISED_GATE_PASS" or not gate["all_numeric_pass"] or
            meta["v21_gate_sha256"] != sha(gate_path) or summary["test_used_for_selection"]):
        raise ValueError("V21 cost-comparison provenance incomplete")
    dataset_path = workspace / config["source_release"] / "data_store/processed/ieee118_acpf/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as ds:
        q, z, train, test = (ds[name] for name in ("q", "z", "train", "test"))
        q_mean, q_scale = ds["q_mean"], ds["q_scale"]
        z_mean, z_scale = ds["z_mean"], ds["z_scale"]
    x_test = ((q[test] - q_mean) / q_scale).astype(np.float32)
    y_test = ((z[test] - z_mean) / z_scale).astype(np.float32)
    projector = np.asarray(meta["projector"], dtype=np.float64)
    physics = make_system("ieee118_acpf")
    rows = []
    for variant, seed in sorted(expected):
        folder = run_root / "runs" / "ieee118_acpf" / variant / str(seed)
        metrics_path, checkpoint_path, vectors_path = (folder / name for name in
                                                       ("metrics.json", "checkpoint.pt", "predictions_test.npz"))
        metrics = json.loads(metrics_path.read_text())
        if (metrics["protocol"] != config["protocol_id"] or
                metrics["variant"] != variant or metrics["seed"] != seed or
                metrics["extra_labels_sha256"] != sha(label_path) or
                metrics["label_quality_audit_sha256"] != sha(quality_path) or
                metrics["dataset_sha256"] != sha(dataset_path) or
                metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                metrics["vectors_sha256"] != sha(vectors_path) or
                metrics["test_used_for_selection"]):
            raise ValueError(f"V21 control metric provenance differs: {variant}/{seed}")
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        warm_path = (workspace / config["source_release"] / "ganar_lw_independent/results" /
                     "ieee118_acpf/pm_relu" / str(seed) / "checkpoint.pt")
        warm = torch.load(warm_path, map_location="cpu", weights_only=False)["state_dict"]
        if variant == "legacy_n":
            if metrics["geometry_sha256"] != sha(meta_path) or metrics["extra_label_count"] != 0:
                raise ValueError(f"V21 geometry variant metadata differs: {seed}")
            model = LayerwiseGANAR(q.shape[1], z.shape[1], projector,
                                   activation="relu", gamma_init=-8.0,
                                   anchor_features=False)
            model.anchor_only = True
        else:
            if metrics["geometry_sha256"] is not None or metrics["extra_label_count"] != 80000:
                raise ValueError(f"V21 label variant metadata differs: {seed}")
            model = GenericAblation(q.shape[1], z.shape[1], np.eye(q.shape[1]),
                                    "relu", mode="capacity", correction_width=1113)
            model.anchor_only = True
        model.load_state_dict(state, strict=True)
        if not all(torch.equal(state["anchor." + key].cpu(),
                               value.to(state["anchor." + key].dtype).cpu())
                   for key, value in warm.items()):
            raise ValueError(f"V21 frozen PM anchor differs: {variant}/{seed}")
        model.double().eval()
        with np.load(vectors_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["test_index"], test):
                raise ValueError(f"V21 test split differs: {variant}/{seed}")
            prediction = saved["prediction_std"].astype(np.float64)
            physical = saved["physical_prediction"].astype(np.float64)
        with torch.no_grad():
            replay = np.concatenate([model(torch.as_tensor(x_test[start:start + 256],
                                                             dtype=torch.float64)).numpy()
                                     for start in range(0, len(test), 256)])
        if not np.allclose(replay, prediction, rtol=0, atol=1e-10):
            raise ValueError(f"V21 checkpoint prediction differs: {variant}/{seed}")
        mse = float(np.mean((prediction - y_test) ** 2))
        residual = statistics.mean(float(np.linalg.norm(physics.residual(state, forcing)) /
                                         math.sqrt(physics.state_dimension))
                                   for state, forcing in zip(physical, q[test]))
        if (not np.isclose(mse, metrics["standardized_test_mse"], rtol=1e-9, atol=1e-12) or
                not np.isclose(residual, metrics["physical_residual_mean"], rtol=1e-9, atol=1e-12)):
            raise ValueError(f"V21 metrics do not replay: {variant}/{seed}")
        rows.append({"variant": variant, "seed": seed,
                     "mse_std": mse, "physical_residual_mean": residual,
                     "trainable_parameters": metrics["trainable_parameters"],
                     "training_wall_sec": metrics["training_wall_sec"],
                     "checkpoint_sha256": sha(checkpoint_path),
                     "vectors_sha256": sha(vectors_path),
                     "warm_checkpoint_sha256": sha(warm_path)})
    pairs = []
    for seed in config["seeds"]:
        g = next(row for row in rows if row["variant"] == "legacy_n" and row["seed"] == seed)
        l = next(row for row in rows if row["variant"] == "capacity_warm_nplus" and row["seed"] == seed)
        gap = abs(g["trainable_parameters"] - l["trainable_parameters"]) / g["trainable_parameters"]
        if gap > .001 or g["warm_checkpoint_sha256"] != l["warm_checkpoint_sha256"]:
            raise ValueError(f"V21 capacity or warm anchor differs: {seed}")
        pairs.append({"seed": seed, "geometry_mse": g["mse_std"],
                      "labels_mse": l["mse_std"],
                      "geometry_residual": g["physical_residual_mean"],
                      "labels_residual": l["physical_residual_mean"],
                      "relative_trainable_parameter_gap": gap})
    geom_wall = gate["global_wall_sec"] + gate["allocation_wall_sec"]
    report = {"status": "PASS_V21_WALL_CAPACITY_SIX_CHECKPOINT_REPLAYS_EXPLORATORY",
              "pairs": pairs,
              "geometry_mse_wins": sum(row["geometry_mse"] < row["labels_mse"] for row in pairs),
              "geometry_residual_wins": sum(row["geometry_residual"] < row["labels_residual"] for row in pairs),
              "geometry_mse_mean": statistics.mean(row["geometry_mse"] for row in pairs),
              "labels_mse_mean": statistics.mean(row["labels_mse"] for row in pairs),
              "geometry_residual_mean": statistics.mean(row["geometry_residual"] for row in pairs),
              "labels_residual_mean": statistics.mean(row["labels_residual"] for row in pairs),
              "v21_response_stage_wall_sec": geom_wall,
              "label_generation_wall_sec": quality["label_wall_sec"],
              "geometry_plus_training_sec": geom_wall + statistics.mean(
                  row["training_wall_sec"] for row in rows if row["variant"] == "legacy_n"),
              "labels_plus_training_sec": quality["label_wall_sec"] + statistics.mean(
                  row["training_wall_sec"] for row in rows if row["variant"] == "capacity_warm_nplus"),
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "source_sha256": {"config": sha(config_path), "summary": sha(summary_path),
                                "labels": sha(label_path), "quality": sha(quality_path),
                                "gate": sha(gate_path), "meta": sha(meta_path),
                                "code": sha(Path(__file__))},
              "claim_boundary": "V21 revised response-stage cost is charged to a legacy projector-only correction, so local descriptor compute is conservatively overcharged. Labels are real and physical; results describe this paired architecture comparison, not a universal full-method cost advantage."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.workspace, args.config, args.root, args.out)
    print(json.dumps({key: report[key] for key in
                      ("status", "geometry_mse_wins", "geometry_residual_wins",
                       "geometry_mse_mean", "labels_mse_mean",
                       "geometry_plus_training_sec", "labels_plus_training_sec")}, indent=2))


if __name__ == "__main__":
    main()
