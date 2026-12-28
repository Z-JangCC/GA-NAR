"""Replay the locked DeepONet cohort and join verified H7 comparators."""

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
from ganar_lw_independent.data import load_independent_dataset
from .run_e06_deeponet_h7 import PairedDeepONet, sha, trainable_count


METHODS = ("pm", "capacity", "generic", "legacy_ganar", "deeponet")


def replay_job(job: dict, manifest: dict, root: Path) -> dict:
    source = Path(manifest["source_root"])
    system, seed = job["system"], job["seed"]
    run_dir = root / system / "deeponet" / str(seed)
    metrics_path = run_dir / "metrics.json"
    metrics = json.loads(metrics_path.read_text())
    checkpoint_path, vectors_path = run_dir / "checkpoint.pt", run_dir / "predictions_test.npz"
    dataset_path = source / "data_store/processed" / system / "dataset.npz"
    warm_path = (source / "ganar_lw_independent/results" / system /
                 f"pm_{job['activation']}" / str(seed) / "checkpoint.pt")
    checks = (("dataset_sha256", dataset_path),
              ("warm_checkpoint_sha256", warm_path),
              ("checkpoint_sha256", checkpoint_path),
              ("vectors_sha256", vectors_path))
    if any(job[key] != sha(path) for key, path in checks[:2]):
        raise ValueError(f"Source hash changed: {system}/{seed}")
    if any(metrics[key] != sha(path) for key, path in checks):
        raise ValueError(f"Run hash changed: {system}/{seed}")
    if (metrics["status"] != "EXPLORATORY_H7_DEEPONET_LEGACY_COMPARISON" or
            metrics["seed"] != seed or metrics["system"] != system or
            metrics["cublas_workspace_config"] != ":4096:8" or
            metrics["paper_faithful_result"] or metrics["test_used_for_selection"]):
        raise ValueError(f"Invalid run metadata: {system}/{seed}")
    data = load_independent_dataset(system, source)
    model = PairedDeepONet(data.x.shape[1], data.y.shape[1], job["activation"],
                           job["width"], job["rank"])
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict(state, strict=True)
    warm = torch.load(warm_path, map_location="cpu", weights_only=False)["state_dict"]
    if not all(torch.equal(state["anchor." + key], value.to(state["anchor." + key].dtype))
               for key, value in warm.items()):
        raise ValueError(f"Paired anchor changed: {system}/{seed}")
    if trainable_count(model) != job["trainable_parameters"]:
        raise ValueError(f"Parameter count changed: {system}/{seed}")
    model.double().eval()
    with torch.no_grad():
        replay = np.concatenate([
            model(torch.as_tensor(data.x[chunk], dtype=torch.float64)).numpy()
            for chunk in np.array_split(data.test, math.ceil(len(data.test) / 256))])
    with np.load(vectors_path, allow_pickle=False) as saved:
        ids = saved["test_index"]
        prediction = saved["prediction_std"]
        physical = saved["physical_prediction"]
        residual = saved["residual_per_sample"]
    if (not np.array_equal(ids, data.test) or prediction.shape != data.y[data.test].shape or
            not np.isfinite(prediction).all() or not np.isfinite(residual).all()):
        raise ValueError(f"Invalid prediction vectors: {system}/{seed}")
    max_replay = float(np.max(np.abs(replay - prediction)))
    mse = float(np.mean((prediction - data.y[data.test]) ** 2))
    residual_mean = float(np.mean(residual))
    with np.load(dataset_path, allow_pickle=False) as raw:
        expected_physical = prediction * raw["z_scale"] + raw["z_mean"]
        q = raw["q"][data.test]
    physics = make_system(system)
    spots = (0, len(ids) // 2, len(ids) - 1)
    max_residual_spot = max(abs(float(np.linalg.norm(physics.residual(physical[i], q[i])) /
                                      math.sqrt(physics.state_dimension)) - residual[i])
                            for i in spots)
    if (max_replay > 2e-8 or
            float(np.max(np.abs(physical - expected_physical))) > 1e-10 or
            max_residual_spot > 1e-10 or
            abs(mse - metrics["mse_std"]) > 1e-12 or
            abs(residual_mean - metrics["residual_mean"]) > 1e-12):
        raise ValueError(f"Checkpoint or metric replay failed: {system}/{seed}")
    return {"system": system, "activation": job["activation"], "seed": seed,
            "method": "deeponet", "mse_std": mse, "residual_mean": residual_mean,
            "trainable_parameters": job["trainable_parameters"],
            "training_wall_sec": metrics["training_wall_sec"],
            "best_epoch": metrics["best_epoch"], "metrics_sha256": sha(metrics_path),
            "checkpoint_sha256": sha(checkpoint_path), "vectors_sha256": sha(vectors_path),
            "max_prediction_replay_error": max_replay,
            "max_residual_spot_error": max_residual_spot,
            "warm_anchor_exact": True}


def verify(manifest_path: Path, run_root: Path, workspace: Path,
           json_path: Path, csv_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    if (manifest["code_sha256"] != sha(Path(__file__).with_name("run_e06_deeponet_h7.py")) or
            len(manifest["jobs"]) != 9 or manifest["seeds"] != [0, 1, 2]):
        raise ValueError("Locked DeepONet manifest is incomplete or code changed")
    new_rows = [replay_job(job, manifest, run_root) for job in manifest["jobs"]]
    prior_path = workspace / "audits/e06_mse_residual_verification.json"
    matched_path = workspace / "audits/e06_matched_controls_verification.json"
    prior = json.loads(prior_path.read_text())
    matched = json.loads(matched_path.read_text())
    if (prior["status"] != "E06_TWO_MATRICES_MSE_AND_RESIDUAL_REPLAYED" or
            matched["status"] != "E06_18_MATCHED_CONTROLS_MSE_AND_RESIDUAL_VERIFIED"):
        raise ValueError("Historical comparator audits have not passed")
    rows = list(new_rows)
    for source in prior["rows"]:
        if (source["cohort"] != "h7_representative_paired_warm" or
                not source["method"].startswith(("ganar_", "pm_"))):
            continue
        method = "legacy_ganar" if source["method"].startswith("ganar_") else "pm"
        rows.append({key: source[key] for key in
                     ("system", "activation", "seed", "mse_std", "residual_mean",
                      "trainable_parameters", "training_wall_sec", "metrics_sha256",
                      "checkpoint_sha256")} | {"method": method})
    for source in matched["rows"]:
        rows.append({key: source[key] for key in
                     ("system", "activation", "seed", "mse_std", "residual_mean",
                      "trainable_parameters", "training_wall_sec", "metrics_sha256",
                      "checkpoint_sha256")} | {"method": source["mode"]})
    expected = {(job["system"], method, seed) for job in manifest["jobs"]
                for method in METHODS for seed in (job["seed"],)}
    actual = {(r["system"], r["method"], r["seed"]) for r in rows}
    if actual != expected or len(rows) != 45:
        raise ValueError(f"Incomplete E06 comparison: {len(rows)} rows")
    rows.sort(key=lambda row: (row["system"], row["method"], row["seed"]))
    summaries = []
    for system in dict.fromkeys(job["system"] for job in manifest["jobs"]):
        for method in METHODS:
            group = [row for row in rows if row["system"] == system and row["method"] == method]
            summaries.append({"system": system, "method": method,
                              "mse_mean": statistics.mean(r["mse_std"] for r in group),
                              "mse_sample_sd": statistics.stdev(r["mse_std"] for r in group),
                              "residual_mean": statistics.mean(r["residual_mean"] for r in group),
                              "residual_sample_sd": statistics.stdev(r["residual_mean"] for r in group),
                              "trainable_parameters": group[0]["trainable_parameters"],
                              "mean_training_wall_sec": statistics.mean(r["training_wall_sec"] for r in group)})
    paired = []
    for system in dict.fromkeys(job["system"] for job in manifest["jobs"]):
        legacy = {r["seed"]: r for r in rows if r["system"] == system and r["method"] == "legacy_ganar"}
        for method in ("pm", "capacity", "generic", "deeponet"):
            other = {r["seed"]: r for r in rows if r["system"] == system and r["method"] == method}
            paired.append({"system": system, "comparator": method,
                           "legacy_mse_wins": sum(legacy[s]["mse_std"] < other[s]["mse_std"] for s in (0, 1, 2)),
                           "legacy_residual_wins": sum(legacy[s]["residual_mean"] < other[s]["residual_mean"] for s in (0, 1, 2)),
                           "paired_mse_delta_mean_legacy_minus_comparator": statistics.mean(
                               legacy[s]["mse_std"] - other[s]["mse_std"] for s in (0, 1, 2)),
                           "paired_residual_delta_mean_legacy_minus_comparator": statistics.mean(
                               legacy[s]["residual_mean"] - other[s]["residual_mean"] for s in (0, 1, 2))})
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    columns = ("system", "activation", "method", "seed", "mse_std", "residual_mean",
               "trainable_parameters", "training_wall_sec", "metrics_sha256", "checkpoint_sha256")
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)
    report = {"status": "PASS_9_DEEPONET_REPLAYS_45_PAIRED_H7_ROWS",
              "scientific_scope": "exploratory legacy H7, not paper-faithful Full GA-NAR",
              "paper_faithful_result": False, "gate_certified": False,
              "test_used_for_selection": False, "same_data_split": True,
              "same_seed_matched_pm_anchor": True,
              "input_information": "standardized q only; fixed output coordinates",
              "additional_physics_calls_deeponet": 0,
              "jobs": len(new_rows), "comparison_rows": len(rows),
              "max_prediction_replay_error": max(r["max_prediction_replay_error"] for r in new_rows),
              "max_residual_spot_error": max(r["max_residual_spot_error"] for r in new_rows),
              "max_parameter_gap_fraction": max(j["relative_parameter_gap"] for j in manifest["jobs"]),
              "manifest_sha256": sha(manifest_path),
              "historical_audit_sha256": {"representative": sha(prior_path),
                                           "matched_controls": sha(matched_path)},
              "per_seed_csv_sha256": sha(csv_path), "summaries": summaries,
              "paired": paired, "new_runs": new_rows}
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.manifest, args.runs, args.workspace, args.out, args.csv)
    print(json.dumps({key: result[key] for key in
                      ("status", "jobs", "comparison_rows", "max_prediction_replay_error",
                       "max_residual_spot_error", "max_parameter_gap_fraction")}, indent=2))


if __name__ == "__main__":
    main()
