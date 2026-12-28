"""Verify no-geometry extra-label baselines against legacy geometry models."""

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
from ganar_lw_independent.models.baselines import MatchedActivation, MatchedReLU


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    workspace = root.parent.parent
    config_path = root / "configs/abok_e05_fair_warm_baseline_v1.json"
    config = json.loads(config_path.read_text())
    full_ieee_cost_path = (root / "rebuttal_runs/ABOK_Q3_IEEE_FULL_GEOMETRY_V1/"
                           "data_store/geometry/ieee118_acpf_v2/cost_summary.json")
    full_ieee_cost = json.loads(full_ieee_cost_path.read_text())
    if (full_ieee_cost["status"] != "PASS_FULL_FRESH_IEEE_V2_GEOMETRY_COST" or
            not full_ieee_cost["center_indices_match_reference"] or
            full_ieee_cost["max_projector_difference"] > 1e-9):
        raise ValueError("full fresh IEEE geometry cost is not verified")
    if (config["protocol_id"] != "ABOK_E05_FAIR_WARM_BASELINE_V1" or
            config["training_seeds"] != [0, 1, 2] or config["epochs"] != 200 or
            config["test_used_for_selection"] or config["pre_outcome_lock"]):
        raise ValueError("fair warm baseline protocol changed")
    source_sha = {"config": sha(config_path), "code": sha(Path(__file__))}
    rows = []
    by_system = []
    for system, spec in config["systems"].items():
        dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" /
                        system / "dataset.npz")
        label_path = root / spec["extra_labels"]
        quality_path = (root / "audits/abok_e05_ieee_equal_calls_label_quality.json"
                        if system == "ieee118_acpf" else
                        root / "audits/e05_heat_equal_solver_label_quality.json")
        quality = json.loads(quality_path.read_text())
        expected_label_hash = (quality["source_sha256"]["labels"] if system == "ieee118_acpf"
                               else quality["source_hashes"]["labels"])
        if (sha(label_path) != expected_label_hash or
                spec["label_nominal_calls"] != spec["geometry_nominal_calls"] or
                spec["extra_label_count"] != quality["label_count"] or
                quality["test_used_for_selection"]):
            raise ValueError(f"label budget is not verified: {system}")
        with np.load(dataset_path, allow_pickle=False) as saved:
            raw = {key: saved[key] for key in saved.files}
        test = raw["test"].astype(int)
        target_std = ((raw["z"][test] - raw["z_mean"]) /
                      raw["z_scale"]).astype(np.float32)
        physics = make_system(system)
        source_sha[f"dataset/{system}"] = sha(dataset_path)
        source_sha[f"labels/{system}"] = sha(label_path)
        source_sha[f"quality/{system}"] = sha(quality_path)
        for seed in config["training_seeds"]:
            run_dir = (root / "rebuttal_runs/ABOK_E05_FAIR_WARM_BASELINE_V1" /
                       system / "baseline_warm_nplus" / str(seed))
            metrics_path = run_dir / "metrics.json"
            checkpoint_path = run_dir / "checkpoint.pt"
            vectors_path = run_dir / "predictions_test.npz"
            warm_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/ganar_lw_independent/results" /
                         system / f"pm_{spec['activation']}" / str(seed) / "checkpoint.pt")
            legacy_path = (root / "rebuttal_runs" /
                           ("ABOK_E05_IEEE_LEGACY_EQUAL_CALLS_V1" if system == "ieee118_acpf"
                            else "ABOK_E05_HEAT_LEGACY_EQUAL_CALLS_V1") /
                           system / "legacy_n" / str(seed) / "metrics.json")
            original_path = (root / "rebuttal_runs/E01" / system / spec["activation"] /
                             "legacy_baseline" / str(seed) / "metrics.json")
            metrics = json.loads(metrics_path.read_text())
            legacy = json.loads(legacy_path.read_text())
            original = json.loads(original_path.read_text())
            if (metrics["protocol"] != config["protocol_id"] or
                    metrics["variant"] != "baseline_warm_nplus" or
                    metrics["seed"] != seed or metrics["system"] != system or
                    metrics["geometry_sha256"] is not None or
                    metrics["train_count"] != len(raw["train"]) + spec["extra_label_count"] or
                    metrics["extra_label_count"] != spec["extra_label_count"] or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["extra_labels_sha256"] != sha(label_path) or
                    metrics["label_quality_audit_sha256"] != sha(quality_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                    metrics["vectors_sha256"] != sha(vectors_path) or
                    metrics["test_used_for_selection"] or metrics["paper_faithful_result"] or
                    legacy["dataset_sha256"] != sha(dataset_path) or
                    legacy["extra_label_count"] != 0 or
                    original["dataset_sha256"] != sha(dataset_path)):
                raise ValueError(f"fair warm comparison artifact differs: {system}/{seed}")
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
            if any("geometry" in key or "projector" in key for key in state):
                raise ValueError(f"no-geometry baseline contains geometry state: {system}/{seed}")
            model = (MatchedReLU(raw["q"].shape[1], raw["z"].shape[1], ff_width=256)
                     if system == "ieee118_acpf" else
                     MatchedActivation(raw["q"].shape[1], raw["z"].shape[1], "softplus", ff_width=256))
            model.load_state_dict(state, strict=True)
            model.double().eval()
            with np.load(vectors_path, allow_pickle=False) as saved:
                if not np.array_equal(saved["test_index"], test):
                    raise ValueError(f"test index differs: {system}/{seed}")
                prediction_std = saved["prediction_std"].astype(np.float64)
                physical = saved["physical_prediction"].astype(np.float64)
            x_test = ((raw["q"][test] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
            replay = []
            with torch.no_grad():
                for start in range(0, len(x_test), 256):
                    replay.append(model(torch.as_tensor(x_test[start:start + 256],
                                                        dtype=torch.float64)).numpy())
            if not np.allclose(np.concatenate(replay), prediction_std, rtol=0, atol=1e-5):
                raise ValueError(f"no-geometry checkpoint does not replay vectors: {system}/{seed}")
            mse = float(np.mean((prediction_std - target_std) ** 2))
            residual = statistics.mean(
                float(np.linalg.norm(physics.residual(pred, q)) /
                      math.sqrt(physics.state_dimension))
                for pred, q in zip(physical, raw["q"][test]))
            if (not np.isclose(mse, metrics["standardized_test_mse"], rtol=1e-9, atol=1e-12) or
                    not np.isclose(residual, metrics["physical_residual_mean"], rtol=1e-9, atol=1e-12)):
                raise ValueError(f"fair warm prediction vectors do not replay: {system}/{seed}")
            rows.append({
                "system": system, "seed": seed,
                "baseline_n_mse": float(original["replayed_mse_std"]),
                "baseline_nplus_mse": mse,
                "geometry_legacy_n_mse": float(legacy["standardized_test_mse"]),
                "baseline_n_residual": float(original["replayed_residual_norm_mean"]),
                "baseline_nplus_residual": residual,
                "geometry_legacy_n_residual": float(legacy["physical_residual_mean"]),
                "baseline_nplus_training_sec": float(metrics["training_wall_sec"]),
                "geometry_legacy_n_training_sec": float(legacy["training_wall_sec"]),
                "frozen_warm_checkpoint_sha256": sha(warm_path),
                "baseline_nplus_checkpoint_sha256": sha(checkpoint_path),
                "baseline_nplus_vectors_sha256": sha(vectors_path),
                "baseline_nplus_metrics_sha256": sha(metrics_path),
                "geometry_legacy_metrics_sha256": sha(legacy_path),
            })
        selected = [row for row in rows if row["system"] == system]
        label_wall = (quality["label_wall_sec"] if system == "ieee118_acpf"
                      else quality["label_wall_sec"])
        geometry_wall = (full_ieee_cost["full_wall_sec"] if system == "ieee118_acpf"
                         else quality["corrected_geometry_wall_sec"])
        by_system.append({
            "system": system, "seeds": len(selected),
            "baseline_n_mse_mean": statistics.mean(r["baseline_n_mse"] for r in selected),
            "baseline_n_residual_mean": statistics.mean(r["baseline_n_residual"] for r in selected),
            "baseline_nplus_mse_mean": statistics.mean(r["baseline_nplus_mse"] for r in selected),
            "geometry_legacy_n_mse_mean": statistics.mean(r["geometry_legacy_n_mse"] for r in selected),
            "baseline_nplus_residual_mean": statistics.mean(r["baseline_nplus_residual"] for r in selected),
            "geometry_legacy_n_residual_mean": statistics.mean(r["geometry_legacy_n_residual"] for r in selected),
            "geometry_mse_win_count": sum(r["geometry_legacy_n_mse"] < r["baseline_nplus_mse"] for r in selected),
            "geometry_residual_win_count": sum(r["geometry_legacy_n_residual"] < r["baseline_nplus_residual"] for r in selected),
            "geometry_build_sec": geometry_wall,
            "extra_label_generation_sec": label_wall,
            "geometry_plus_training_sec": geometry_wall + statistics.mean(
                r["geometry_legacy_n_training_sec"] for r in selected),
            "labels_plus_training_sec": label_wall + statistics.mean(
                r["baseline_nplus_training_sec"] for r in selected),
            "nominal_calls_each": spec["geometry_nominal_calls"],
            "geometry_cost_matches_legacy_dataset": system != "ieee118_acpf",
        })
    if len(rows) != 6:
        raise ValueError("fair warm comparison is incomplete")
    source_sha["ieee_full_geometry_cost"] = sha(full_ieee_cost_path)
    result = {
        "status": "PASS_FAIR_WARM_BASELINE_SIX_RUNS_EXPLORATORY",
        "rows": rows, "by_system": by_system,
        "source_sha256": source_sha,
        "test_used_for_selection": False,
        "paper_faithful_result": False,
        "claim_boundary": "No-geometry baseline(N+extra) and legacy geometry(N) share seed-matched frozen PM anchor and the same 200-epoch optimizer loop. This post-prior-outcome diagnostic is exploratory; IEEE geometry timing is measured on a compatible 180-output v2 bank, not the archived 181-output bank."
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.out)
    print(json.dumps({"status": result["status"], "by_system": result["by_system"]}, indent=2))


if __name__ == "__main__":
    main()
