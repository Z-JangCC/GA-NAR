"""Strict replay of wall-near label controls against frozen geometry-N runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.ablation import GenericAblation


EXPERIMENT = "ABOK_Q3_WALL_NEAR_CAPACITY_V1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, config_path: Path, output: Path, table: Path) -> dict:
    torch.set_num_threads(1)
    root, config_path, output, table = (path.resolve() for path in
                                        (root, config_path, output, table))
    workspace = root.parent.parent
    config = json.loads(config_path.read_text())
    summary_path = root / "rebuttal_runs" / EXPERIMENT / "summary.json"
    summary = json.loads(summary_path.read_text())
    expected = {(system, seed) for system in config["systems"]
                for seed in config["train_seeds"]}
    if (summary["status"] != "EXPLORATORY_COMPLETE" or summary["jobs"] != 6 or
            summary["failures"] or summary["config_sha256"] != sha(config_path) or
            {(row["system"], row["seed"]) for row in summary["results"]} != expected or
            summary["test_used_for_selection"] or summary["paper_faithful_result"]):
        raise ValueError("Wall-near six-run matrix is incomplete")
    rows, by_system = [], []
    source_hashes = {"config": sha(config_path), "launcher": sha(summary_path),
                     "code": sha(Path(__file__))}
    capacity_lock_path = root / "configs/abok_e05_capacity_extra_labels_v1.json"
    capacity_lock = json.loads(capacity_lock_path.read_text())
    if capacity_lock["protocol_id"] != "ABOK_E05_CAPACITY_EXTRA_LABELS_V1":
        raise ValueError("Legacy trainable-count lock changed")
    source_hashes["legacy_capacity_lock"] = sha(capacity_lock_path)
    for system, spec in config["systems"].items():
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        label_path = root / spec["labels"]
        label_summary_path = root / spec["label_summary"]
        label_summary = json.loads(label_summary_path.read_text())
        cost_path = root / spec["geometry_cost"]
        cost = json.loads(cost_path.read_text())
        with np.load(dataset_path, allow_pickle=False) as saved:
            raw = {key: saved[key] for key in saved.files}
        with np.load(label_path, allow_pickle=False) as extra:
            if (len(extra["q"]) != spec["label_count"] or
                    extra["z"].shape != (spec["label_count"], raw["z"].shape[1])):
                raise ValueError(f"Changed extra label pool: {system}")
        test = raw["test"].astype(int)
        x_test = ((raw["q"][test] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
        target = ((raw["z"][test] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
        physics = make_system(system)
        if system == "ieee118_acpf":
            quality_path = root / spec["label_quality"]
            quality = json.loads(quality_path.read_text())
            label_wall = label_summary["label_wall_sec"]
            geometry_wall = cost["full_wall_sec"]
            if (quality["source_hashes"]["labels"] != sha(label_path) or
                    any(quality["split_overlaps"].values()) or
                    quality["max_physical_residual"] > 1e-8):
                raise ValueError("IEEE wall-near label quality changed")
        else:
            quality_path = label_summary_path
            label_wall = label_summary["label_wall_sec"]
            geometry_wall = cost["fresh_geometry_wall_sec"]
            if (label_summary["source_sha256"]["labels"] != sha(label_path) or
                    any(label_summary["split_and_pool_overlaps"].values()) or
                    label_summary["max_physical_residual"] > 1e-8):
                raise ValueError("Heat wall-near label quality changed")
        source_hashes[f"dataset/{system}"] = sha(dataset_path)
        source_hashes[f"labels/{system}"] = sha(label_path)
        source_hashes[f"quality/{system}"] = sha(quality_path)
        source_hashes[f"geometry_cost/{system}"] = sha(cost_path)
        for seed in config["train_seeds"]:
            run_dir = root / "rebuttal_runs" / EXPERIMENT / system / "capacity_warm_nplus" / str(seed)
            metrics_path, checkpoint_path, vectors_path = (run_dir / name for name in
                                                           ("metrics.json", "checkpoint.pt", "predictions_test.npz"))
            metrics = json.loads(metrics_path.read_text())
            legacy_path = (root / "rebuttal_runs" /
                           ("ABOK_E05_IEEE_LEGACY_EQUAL_CALLS_V1" if system == "ieee118_acpf"
                            else "ABOK_E05_HEAT_LEGACY_EQUAL_CALLS_V1") /
                           system / "legacy_n" / str(seed) / "metrics.json")
            legacy = json.loads(legacy_path.read_text())
            warm_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/ganar_lw_independent/results" /
                         system / ("pm_relu" if system == "ieee118_acpf" else "pm_softplus") /
                         str(seed) / "checkpoint.pt")
            if (metrics["protocol"] != EXPERIMENT or
                    metrics["variant"] != "capacity_warm_nplus" or
                    metrics["seed"] != seed or metrics["system"] != system or
                    metrics["extra_label_count"] != spec["label_count"] or
                    metrics["train_count"] != len(raw["train"]) + spec["label_count"] or
                    metrics["geometry_sha256"] is not None or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["extra_labels_sha256"] != sha(label_path) or
                    metrics["label_quality_audit_sha256"] != sha(quality_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                    metrics["vectors_sha256"] != sha(vectors_path) or
                    metrics["test_used_for_selection"] or metrics["paper_faithful_result"] or
                    legacy["extra_label_count"] != 0 or
                    legacy["dataset_sha256"] != sha(dataset_path)):
                raise ValueError(f"Invalid wall-near run: {system}/{seed}")
            legacy_parameters = capacity_lock["systems"][system]["legacy_trainable_parameters"]
            capacity_gap = (abs(metrics["trainable_parameters"] - legacy_parameters) /
                            legacy_parameters)
            if capacity_gap > 0.001:
                raise ValueError(f"Capacity differs by more than 0.1%: {system}/{seed}")
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
            warm_state = torch.load(warm_path, map_location="cpu", weights_only=False)["state_dict"]
            if not all(torch.equal(state["anchor." + key].cpu(),
                                   value.to(state["anchor." + key].dtype).cpu())
                       for key, value in warm_state.items()):
                raise ValueError(f"Frozen PM anchor changed: {system}/{seed}")
            model = GenericAblation(raw["q"].shape[1], raw["z"].shape[1],
                                    np.eye(raw["q"].shape[1]),
                                    "relu" if system == "ieee118_acpf" else "softplus",
                                    mode="capacity", correction_width=spec["capacity_width"])
            model.load_state_dict(state, strict=True)
            model.double().eval()
            with np.load(vectors_path, allow_pickle=False) as saved:
                if not np.array_equal(saved["test_index"], test):
                    raise ValueError(f"Test split changed: {system}/{seed}")
                prediction = saved["prediction_std"].astype(np.float64)
                physical = saved["physical_prediction"].astype(np.float64)
            with torch.no_grad():
                replay = np.concatenate([model(torch.as_tensor(x_test[start:start + 256],
                                                                 dtype=torch.float64)).numpy()
                                         for start in range(0, len(x_test), 256)])
            if not np.allclose(replay, prediction, rtol=0, atol=1e-10):
                raise ValueError(f"Checkpoint prediction differs: {system}/{seed}")
            mse = float(np.mean((prediction - target) ** 2))
            residual = statistics.mean(
                float(np.linalg.norm(physics.residual(pred, q)) /
                      math.sqrt(physics.state_dimension))
                for pred, q in zip(physical, raw["q"][test]))
            if (not np.isclose(mse, metrics["standardized_test_mse"], rtol=1e-9, atol=1e-12) or
                    not np.isclose(residual, metrics["physical_residual_mean"], rtol=1e-9, atol=1e-12)):
                raise ValueError(f"Metrics do not replay: {system}/{seed}")
            rows.append({"system": system, "seed": seed,
                         "extra_label_count": spec["label_count"],
                         "capacity_mse": mse,
                         "geometry_mse": legacy["standardized_test_mse"],
                         "capacity_residual": residual,
                         "geometry_residual": legacy["physical_residual_mean"],
                         "capacity_train_sec": metrics["training_wall_sec"],
                         "geometry_train_sec": legacy["training_wall_sec"],
                         "relative_trainable_parameter_gap": capacity_gap,
                         "capacity_checkpoint_sha256": sha(checkpoint_path),
                         "capacity_vectors_sha256": sha(vectors_path),
                         "geometry_metrics_sha256": sha(legacy_path)})
        group = [row for row in rows if row["system"] == system]
        by_system.append({
            "system": system, "seeds": len(group), "extra_label_count": spec["label_count"],
            "label_generation_sec": label_wall, "geometry_construction_sec": geometry_wall,
            "label_to_geometry_wall_ratio": label_wall / geometry_wall,
            "nominal_label_calls": (10 if system == "ieee118_acpf" else 4) * spec["label_count"],
            "nominal_geometry_calls": 327680 if system == "ieee118_acpf" else 163840,
            "capacity_mse_mean": statistics.mean(row["capacity_mse"] for row in group),
            "geometry_mse_mean": statistics.mean(row["geometry_mse"] for row in group),
            "capacity_residual_mean": statistics.mean(row["capacity_residual"] for row in group),
            "geometry_residual_mean": statistics.mean(row["geometry_residual"] for row in group),
            "geometry_mse_wins": sum(row["geometry_mse"] < row["capacity_mse"] for row in group),
            "geometry_residual_wins": sum(row["geometry_residual"] < row["capacity_residual"] for row in group),
            "max_relative_trainable_parameter_gap": max(row["relative_trainable_parameter_gap"] for row in group),
            "label_plus_training_sec": label_wall + statistics.mean(row["capacity_train_sec"] for row in group),
            "geometry_plus_training_sec": geometry_wall + statistics.mean(row["geometry_train_sec"] for row in group),
        })
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    source_hashes["table"] = sha(table)
    result = {"status": "PASS_SIX_WALL_NEAR_CAPACITY_REPLAYS_EXPLORATORY",
              "rows": rows, "by_system": by_system,
              "test_used_for_selection": False, "paper_faithful_result": False,
              "source_sha256": source_hashes,
              "claim_boundary": "Fixed-count, realized-wall-near extra-label comparison against a prior geometry-N legacy correction. All six seeds and both metrics are reported. Generation wall times are separately measured; nominal physics calls, active architectures and training time differ. Designed after prior test outcomes."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.config, args.out, args.table)
    print(json.dumps({"status": result["status"], "by_system": result["by_system"]}, indent=2))


if __name__ == "__main__":
    main()
