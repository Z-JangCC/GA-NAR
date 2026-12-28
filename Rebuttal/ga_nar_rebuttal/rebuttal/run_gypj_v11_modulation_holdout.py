"""Freeze, generate and evaluate a fresh IEEE solver holdout for alpha on/off."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_e06_deeponet_h7 import sha


CONFIG = "configs/gypj_v11_modulation_holdout_v1.json"
MANIFEST = "configs/gypj_v11_modulation_holdout_locked_v1.json"


def row_hashes(rows: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
            for row in rows}


def source_paths(root: Path, config: dict) -> dict[str, Path]:
    paths = {
        "config": root / CONFIG,
        "dataset": root / config["source_dataset"],
        "geometry": root / config["geometry_targets"],
        "validation_audit": root / config["reference_validation_audit"],
        "training_audit": root / config["reference_training_audit"],
        "previous_holdout": root / config["previous_holdout"],
        "model_code": root / "rebuttal/model.py",
        "solver_code": root.parents[1] / "ganar/data/dataset.py",
    }
    for index, relative in enumerate(config["other_label_pools"]):
        paths[f"other_pool_{index}"] = root / relative
    for seed in config["seeds"]:
        folder = root / config["checkpoint_root"] / str(seed)
        paths[f"checkpoint_{seed}"] = folder / "checkpoint.pt"
        paths[f"training_metrics_{seed}"] = folder / "metrics.json"
    return paths


def validate_config(config: dict) -> None:
    if (config["protocol_id"] != "GYPJ_V11_FROZEN_LAYER_MODULATION_REAL_IEEE_HOLDOUT" or
            config["system"] != "ieee118_acpf" or
            config["count"] != 2000 or config["solver_workers"] != 8 or
            config["seeds"] != [0, 1, 2] or
            config["adapter_scales"] != [0.0, 0.01] or
            config["test_used_for_training_or_selection"] or
            config["geometry_gate_certified"]):
        raise ValueError("GypJ V11 locked design changed")


def prepare(root: Path) -> dict:
    config = json.loads((root / CONFIG).read_text())
    validate_config(config)
    manifest_path = root / MANIFEST
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    paths = source_paths(root, config)
    validation = json.loads(paths["validation_audit"].read_text())
    training = json.loads(paths["training_audit"].read_text())
    if (validation["status"] != "GYPJ_V10_VALIDATION_GEOMETRY_PATH_EFFECT_AUDITED" or
            validation["independent_holdout_used"] or
            training["status"] != "PASS_G1_IEEE_V10_PHYSICS_TRAINING_VALIDATION_ONLY" or
            training["independent_holdout_evaluated"]):
        raise ValueError("Reference checkpoint or validation evidence changed")
    for seed in config["seeds"]:
        metrics = json.loads(paths[f"training_metrics_{seed}"].read_text())
        if (metrics["seed"] != seed or
                metrics["source_hashes"]["checkpoint"] != sha(paths[f"checkpoint_{seed}"]) or
                metrics["independent_holdout_evaluated"] or
                metrics["original_test_evaluated"]):
            raise ValueError(f"Frozen model identity differs: {seed}")
    manifest = {"status": "GYPJ_V11_PRELOCKED_FROZEN_MODELS_AND_ALPHA_INTERVENTION",
                "protocol_id": config["protocol_id"], "seeds": config["seeds"],
                "adapter_scales": config["adapter_scales"],
                "sampler_seed": config["sampler_seed"], "count": config["count"],
                "code_sha256": sha(Path(__file__)),
                "source_hashes": {key: sha(path) for key, path in paths.items()},
                "model_selection": "completed on original validation before this holdout",
                "test_used_for_training_or_selection": False,
                "geometry_gate_certified": False,
                "claim_boundary": config["claim_boundary"]}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def check_lock(root: Path) -> tuple[dict, dict, dict]:
    config = json.loads((root / CONFIG).read_text())
    validate_config(config)
    manifest = json.loads((root / MANIFEST).read_text())
    paths = source_paths(root, config)
    if (manifest["status"] != "GYPJ_V11_PRELOCKED_FROZEN_MODELS_AND_ALPHA_INTERVENTION" or
            manifest["code_sha256"] != sha(Path(__file__)) or
            any(sha(path) != manifest["source_hashes"][key]
                for key, path in paths.items())):
        raise ValueError("GypJ V11 prelock or source hash changed")
    return config, manifest, paths


def generate(root: Path) -> dict:
    config, manifest, paths = check_lock(root)
    output = root / config["output"]
    if output.exists():
        raise FileExistsError(output)
    system = make_system("ieee118_acpf")
    rng = np.random.default_rng(config["sampler_seed"])
    scale = rng.uniform(.85, 1.15, (config["count"], 1))
    epsilon = rng.uniform(-.05, .05,
                          (config["count"], system.parameter_dimension))
    q = scale * (1 + epsilon)
    candidate_hashes = row_hashes(q)
    if len(candidate_hashes) != len(q):
        raise ValueError("Fresh holdout contains duplicate inputs")
    with np.load(paths["dataset"], allow_pickle=False) as data:
        existing = data["q"]
        splits = {name: data[name].astype(int) for name in ("train", "val", "test")}
        removed = data["removed_output_indices"].astype(int)
        fixed = data["fixed_output_values"]
    overlaps = {name: len(candidate_hashes & row_hashes(existing[indices]))
                for name, indices in splits.items()}
    for key in ("previous_holdout", "other_pool_0", "other_pool_1"):
        with np.load(paths[key], allow_pickle=False) as data:
            overlaps[key] = len(candidate_hashes & row_hashes(data["q"]))
    if any(overlaps.values()):
        raise ValueError(f"Fresh holdout overlaps historical inputs: {overlaps}")
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
                                     [("ieee118_acpf", values) for values in
                                      np.array_split(q, config["solver_workers"])])))
    wall = time.perf_counter() - started
    if (z.shape != (len(q), system.state_dimension) or
            not np.isfinite(z).all() or
            not np.allclose(z[:, removed], fixed, atol=1e-10, rtol=0)):
        raise ValueError("Fresh physical labels have incorrect shape or fixed coordinate")
    physical_residual = np.asarray([
        np.linalg.norm(system.residual(state, parameter)) /
        math.sqrt(system.state_dimension)
        for state, parameter in zip(z, q)])
    if (not np.isfinite(physical_residual).all() or
            physical_residual.max() > config["physical_label_residual_max"]):
        raise ValueError("Fresh labels fail the physical solver residual check")
    output.mkdir(parents=True)
    labels = output / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "GYPJ_V11_REAL_IEEE_LABELS_FROZEN_NOT_MODEL_EVALUATED",
              "count": len(q), "unique_inputs": len(candidate_hashes),
              "overlaps": overlaps, "sampler_seed": config["sampler_seed"],
              "solver_workers": config["solver_workers"],
              "label_wall_sec": wall,
              "nominal_continuation_solver_calls": 10 * len(q),
              "max_physical_label_residual": float(physical_residual.max()),
              "model_evaluation_started": False,
              "test_used_for_training_or_selection": False,
              "source_hashes": {"manifest": sha(root / MANIFEST),
                                "dataset": sha(paths["dataset"]),
                                "labels": sha(labels), "code": sha(Path(__file__))}}
    (output / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate(root: Path) -> dict:
    config, manifest, paths = check_lock(root)
    output = root / config["output"]
    quality_path, labels_path = output / "label_quality.json", output / "labels.npz"
    if (output / "evaluation.json").exists():
        raise FileExistsError("V11 holdout already evaluated")
    quality = json.loads(quality_path.read_text())
    if (quality["status"] != "GYPJ_V11_REAL_IEEE_LABELS_FROZEN_NOT_MODEL_EVALUATED" or
            quality["model_evaluation_started"] or
            quality["source_hashes"]["manifest"] != sha(root / MANIFEST) or
            quality["source_hashes"]["labels"] != sha(labels_path) or
            any(quality["overlaps"].values())):
        raise ValueError("Fresh holdout quality not certified before model evaluation")
    with np.load(paths["dataset"], allow_pickle=False) as data:
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(paths["geometry"], allow_pickle=False) as geometry:
        projector = geometry["projector"]
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    x = (q - q_mean) / q_scale
    target = (z[:, retained] - z_mean) / z_scale
    system = make_system("ieee118_acpf")
    rows = []
    for seed in config["seeds"]:
        checkpoint = paths[f"checkpoint_{seed}"]
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.double().eval()
        for alpha in config["adapter_scales"]:
            model.adapter_scale = alpha
            with torch.no_grad():
                prediction = np.concatenate([
                    model(torch.as_tensor(chunk, dtype=torch.float64)).numpy()
                    for chunk in np.array_split(x, math.ceil(len(x) / 256))])
            full = np.empty((len(q), 181), dtype=np.float64)
            full[:, retained] = prediction * z_scale + z_mean
            full[:, removed] = fixed
            residual = np.asarray([
                np.linalg.norm(system.residual(state, parameter)) /
                math.sqrt(system.state_dimension)
                for state, parameter in zip(full, q)])
            if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
                raise ValueError(f"Nonfinite V11 prediction for seed {seed}, alpha {alpha}")
            folder = output / str(seed) / ("alpha_on" if alpha else "alpha_zero")
            folder.mkdir(parents=True, exist_ok=False)
            vectors = folder / "predictions.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=full, residual_per_sample=residual)
            rows.append({"seed": seed, "adapter_scale": alpha,
                         "mse_std": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "physical_residual_sample_sd": float(np.std(residual, ddof=1)),
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vectors)})
    paired = []
    for seed in config["seeds"]:
        off, = (row for row in rows if row["seed"] == seed and row["adapter_scale"] == 0)
        on, = (row for row in rows if row["seed"] == seed and row["adapter_scale"] == .01)
        paired.append({"seed": seed, "on_minus_off_mse": on["mse_std"] - off["mse_std"],
                       "on_minus_off_residual": (on["physical_residual_mean"] -
                                                 off["physical_residual_mean"])})
    on_rows = [row for row in rows if row["adapter_scale"] == .01]
    off_rows = [row for row in rows if row["adapter_scale"] == 0]
    report = {"status": "GYPJ_V11_FRESH_IEEE_HOLDOUT_ALPHA_INTERVENTION_EVALUATED",
              "holdout_count": len(q), "seeds": config["seeds"],
              "rows": rows, "paired": paired,
              "alpha_on_mse_mean": statistics.mean(row["mse_std"] for row in on_rows),
              "alpha_zero_mse_mean": statistics.mean(row["mse_std"] for row in off_rows),
              "alpha_on_residual_mean": statistics.mean(row["physical_residual_mean"] for row in on_rows),
              "alpha_zero_residual_mean": statistics.mean(row["physical_residual_mean"] for row in off_rows),
              "alpha_on_mse_wins": sum(row["on_minus_off_mse"] < 0 for row in paired),
              "alpha_on_residual_wins": sum(row["on_minus_off_residual"] < 0 for row in paired),
              "fixed_checkpoint_intervention_only": True,
              "test_used_for_training_or_selection": False,
              "geometry_gate_certified": False, "paper_faithful_result": False,
              "source_hashes": {"manifest": sha(root / MANIFEST),
                                "quality": sha(quality_path),
                                "labels": sha(labels_path),
                                "code": sha(Path(__file__))},
              "claim_boundary": config["claim_boundary"]}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("action", choices=("prepare", "generate", "evaluate"))
    args = parser.parse_args()
    root = args.root.resolve()
    report = {"prepare": prepare, "generate": generate, "evaluate": evaluate}[args.action](root)
    keys = ("status", "count", "max_physical_label_residual", "alpha_on_mse_mean",
            "alpha_zero_mse_mean", "alpha_on_residual_mean",
            "alpha_zero_residual_mean", "alpha_on_mse_wins", "alpha_on_residual_wins")
    print(json.dumps({key: report[key] for key in keys if key in report}, indent=2))


if __name__ == "__main__":
    main()
