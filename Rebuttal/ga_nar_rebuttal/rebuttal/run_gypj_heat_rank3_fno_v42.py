"""Matched Heat FNO test of a passed revised rank-3 geometry bank."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal import run_e06_joint_operator as trainer
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays

CONFIG = ROOT / "configs/gypj_heat_rank3_fno_v42.json"
LOCK = ROOT / "configs/gypj_heat_rank3_fno_locked_v42.json"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_RANK3_FNO_V42"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_RANK3_FNO_HOLDOUT_V42"
EVALUATION = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_RANK3_FNO_EVAL_V42"
TARGETS = ROOT / "rebuttal_runs/LRKZ_HEAT_REVISED_TARGETS_V51/targets.npz"
VARIANTS = ("physical", "rank_matched_random", "physical_projector_uniform_pi")
SYSTEM = "nonlinear_heat_fem"
ORIGINAL_FACTORY = trainer.make_network


def source():
    cfg = json.loads(CONFIG.read_text())
    parent = ROOT / cfg["source_parent"]
    target_audit = ROOT / cfg["source_target_audit"]
    gate = ROOT / cfg["source_gate"]
    original_dir = ROOT / cfg["source_original"]
    raw, _, _, _, _, dataset, _, _ = system_arrays(SYSTEM)
    with np.load(TARGETS, allow_pickle=False) as saved:
        ids, centers, rho, pi, projectors = (saved[key].copy() for key in
                                               ("center_indices", "centers", "rho", "pi", "projectors"))
    return cfg, parent, target_audit, gate, original_dir, raw, dataset, ids, centers, rho, pi, projectors


def variant_arrays(variant: str, seed: int):
    cfg, _, _, _, _, raw, _, ids, centers, rho, pi, projectors = source()
    if variant not in VARIANTS or seed not in cfg["seeds"]:
        raise ValueError("unregistered V42 arm")
    slot = seed + 1 if variant == "rank_matched_random" else 0
    target_pi = np.full_like(pi[0], .5) if variant == "physical_projector_uniform_pi" else pi[slot]
    if (ids.shape != (512,) or centers.shape != (512, 16) or rho.shape != (512,) or
            not np.array_equal(centers, raw["q"][ids]) or
            not np.isin(ids, raw["train"]).all() or
            np.intersect1d(ids, raw["val"]).size or np.intersect1d(ids, raw["test"]).size or
            abs(float(np.trace(projectors[slot])) - 3) > 1e-8 or
            not np.allclose(target_pi.sum(axis=1), 1, atol=1e-10)):
        raise ValueError("V42 rank-3 targets do not match the GypJ data split")
    return ids, centers, rho, target_pi, projectors[slot]


def model(seed: int, raw: dict, projector: np.ndarray):
    net = ORIGINAL_FACTORY(SYSTEM, "physics", seed, raw, projector)
    net.modulator.adapter_scale = json.loads(CONFIG.read_text())["adapter_scale"]
    return net


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg, parent_path, audit_path, gate_path, original_dir, raw, dataset, *_ = source()
    parent, audit, gate = (json.loads(path.read_text()) for path in
                           (parent_path, audit_path, gate_path))
    if (cfg["status"] != "LOCKED_GYPJ_HEAT_RANK3_FNO_V42_STRONGER_SCALE_BEFORE_MODEL_OUTCOMES" or
            cfg["modes"] != ["original", *VARIANTS] or cfg["seeds"] != [0, 1, 2] or
            cfg["epochs"] != parent["epochs"][SYSTEM] or
            cfg["patience"] != parent["patience"] or
            cfg["lambda_rho"] != parent["lambda_rho"] or
            cfg["lambda_pi"] != parent["lambda_pi"] or
            cfg["test_or_holdout_used_for_training_or_selection"] or
            audit["status"] != "PASS_LRKZ_V51_HEAT_MATCHED_PASSED_GATE_TARGETS" or
            audit["source_hashes"]["targets"] != sha(TARGETS) or
            gate["status"] != "LRKZ_V50_REVISED_NUMERIC_GATE_PASS" or
            gate["rank"] != 3 or not gate["all_numeric_pass"] or
            parent["source_hashes"][f"{SYSTEM}:dataset"] != sha(dataset)):
        raise ValueError("V42 source or locked protocol differs")
    records = []
    for seed in cfg["seeds"]:
        job, = (row for row in parent["jobs"] if row["system"] == SYSTEM and row["seed"] == seed)
        original_file = original_dir / str(seed) / "checkpoint.pt"
        original_metrics = json.loads((original_file.parent / "metrics.json").read_text())
        if (original_metrics["manifest_sha256"] != sha(parent_path) or
                original_metrics["checkpoint_sha256"] != sha(original_file) or
                original_metrics["initial_backbone_state_sha256"] != job["initial_backbone_state_sha256"]):
            raise ValueError("V42 original FNO reference differs")
        initialized = []
        for variant in VARIANTS:
            _, _, _, _, projector = variant_arrays(variant, seed)
            net = model(seed, raw, projector)
            if state_sha(net.backbone.state_dict()) != job["initial_backbone_state_sha256"]:
                raise ValueError("V42 initial FNO backbone differs")
            initialized.append(net)
        if (not all(torch.equal(a, b) for left, right in zip(initialized, initialized[1:])
                    for a, b in zip(left.modulator.parameters(), right.modulator.parameters())) or
                len({sum(p.numel() for p in net.modulator.parameters()) for net in initialized}) != 1):
            raise ValueError("V42 adapters differ in initialization or capacity")
        records.append({"seed": seed, "initial_backbone_sha256": job["initial_backbone_state_sha256"],
                        "original_checkpoint_sha256": sha(original_file),
                        "original_parameters": job["baseline_trainable_parameters"],
                        "adapter_parameters": job["adapter_trainable_parameters"]})
    hashes = {"config": sha(CONFIG), "parent": sha(parent_path), "targets": sha(TARGETS),
              "target_audit": sha(audit_path), "gate": sha(gate_path), "dataset": sha(dataset),
              "runner": sha(Path(__file__)),
              "wrapper": sha(ROOT / "rebuttal/operator_backbone_ganar.py")}
    lock = {"status": "LOCKED_GYPJ_HEAT_RANK3_FNO_V42", "config": cfg,
            "records": records, "source_hashes": hashes,
            "test_or_holdout_used_for_selection": False,
            "submitted_appendix_j_certified": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def train(variant: str, seed: int, device: str):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
    lock = json.loads(LOCK.read_text())
    cfg, parent_path, audit_path, gate_path, _, raw, dataset, *_ = source()
    if (lock["status"] != "LOCKED_GYPJ_HEAT_RANK3_FNO_V42" or
            variant not in VARIANTS or seed not in cfg["seeds"] or
            any(lock["source_hashes"][key] != sha(path) for key, path in
                (("config", CONFIG), ("parent", parent_path), ("targets", TARGETS),
                 ("target_audit", audit_path), ("gate", gate_path),
                 ("dataset", dataset), ("runner", Path(__file__)),
                 ("wrapper", ROOT / "rebuttal/operator_backbone_ganar.py")))):
        raise ValueError("V42 source changed after lock")
    _, centers, rho, pi, projector = variant_arrays(variant, seed)
    manifest = copy.deepcopy(json.loads(parent_path.read_text()))
    manifest["source_hashes"][f"{SYSTEM}:geometry"] = sha(TARGETS)
    manifest["scope"] = cfg["scope"] + f" Variant={variant}; seed={seed}."
    manifest["v42_lock_sha256"] = sha(LOCK)
    manifest["v42_variant"] = variant
    manifest_path = ROOT / f"configs/gypj_heat_rank3_fno_{variant}_{seed}_locked_v42.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("V42 per-job manifest changed")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    original_arrays = trainer.system_arrays
    original_network = trainer.make_network
    original_shuffle = trainer.shuffle_order
    trainer.system_arrays = lambda system: (raw, centers, rho, pi, projector, dataset, TARGETS, None)
    trainer.make_network = lambda system, mode, current_seed, current_raw, current_projector: model(
        current_seed, current_raw, current_projector)
    trainer.shuffle_order = lambda system, current_seed, count: np.arange(count)
    try:
        report = trainer.train(manifest_path, TRAINING / variant, SYSTEM, "physics", seed, device)
    finally:
        trainer.system_arrays = original_arrays
        trainer.make_network = original_network
        trainer.shuffle_order = original_shuffle
    return report


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest() for row in rows}


def generate_holdout():
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    lock = json.loads(LOCK.read_text())
    cfg, _, _, _, _, raw, dataset, *_ = source()
    for variant in VARIANTS:
        for seed in cfg["seeds"]:
            if not (TRAINING / variant / SYSTEM / "physics" / str(seed) / "metrics.json").exists():
                raise ValueError("V42 holdout requires all nine frozen models")
    q = np.random.default_rng(cfg["holdout_seed"]).uniform(-1, 1, (cfg["holdout_count"], 16))
    with ProcessPoolExecutor(max_workers=8) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
                          [(SYSTEM, part) for part in np.array_split(q, 8)])))
    physical = make_system(SYSTEM)
    residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                           math.sqrt(physical.state_dimension) for state, parameter in zip(z, q)])
    if (z.shape != (len(q), physical.state_dimension) or not np.isfinite(z).all() or
            residual.max() > cfg["holdout_max_physical_residual"]):
        raise ValueError("V42 new physical labels invalid")
    fresh = row_hashes(q)
    overlap = {key: len(fresh & row_hashes(raw["q"][raw[key].astype(int)]))
               for key in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 16:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError("V42 holdout input overlaps prior data")
    HOLDOUT.mkdir(parents=True)
    labels = HOLDOUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "PASS_GYPJ_HEAT_RANK3_FNO_V42_HOLDOUT_UNEVALUATED",
              "count": len(q), "max_physical_label_residual": float(residual.max()),
              "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
              "lock_sha256": sha(LOCK), "dataset_sha256": sha(dataset),
              "model_evaluation_started": False}
    (HOLDOUT / "label_quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def checkpoint(variant: str, seed: int, raw: dict):
    if variant == "original":
        cfg = json.loads(CONFIG.read_text())
        path = ROOT / cfg["source_original"] / str(seed) / "checkpoint.pt"
        net = trainer.initial_backbone(SYSTEM, seed, raw)
    else:
        path = TRAINING / variant / SYSTEM / "physics" / str(seed) / "checkpoint.pt"
        _, _, _, _, projector = variant_arrays(variant, seed)
        net = model(seed, raw, projector)
    metrics = json.loads((path.parent / "metrics.json").read_text())
    if metrics["checkpoint_sha256"] != sha(path) or metrics["test_or_holdout_used_for_selection"]:
        raise ValueError("V42 checkpoint changed")
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    return net.double().eval(), metrics, path


def evaluate():
    if EVALUATION.exists():
        raise FileExistsError(EVALUATION)
    cfg, _, _, _, _, raw, dataset, *_ = source()
    lock = json.loads(LOCK.read_text())
    quality = json.loads((HOLDOUT / "label_quality.json").read_text())
    labels = HOLDOUT / "labels.npz"
    if (quality["status"] != "PASS_GYPJ_HEAT_RANK3_FNO_V42_HOLDOUT_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or quality["lock_sha256"] != sha(LOCK) or
            quality["dataset_sha256"] != sha(dataset) or
            any(quality["exact_input_overlaps"].values()) or lock["source_hashes"]["config"] != sha(CONFIG)):
        raise ValueError("V42 holdout and source lock changed")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system(SYSTEM)
    rows = []
    for seed in cfg["seeds"]:
        for variant in cfg["modes"]:
            net, metrics, path = checkpoint(variant, seed, raw)
            with torch.no_grad():
                pred = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                       for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = pred * raw["z_scale"] + raw["z_mean"]
            residual = np.asarray([np.linalg.norm(physics.residual(value, parameter)) /
                                   math.sqrt(physics.state_dimension) for value, parameter in zip(state, q)])
            folder = EVALUATION / variant / str(seed)
            folder.mkdir(parents=True)
            vector = folder / "vectors.npz"
            np.savez_compressed(vector, prediction_std=pred, physical_prediction=state,
                                residual_per_sample=residual)
            rows.append({"seed": seed, "variant": variant,
                         "standardized_mse": float(np.mean((pred - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "training_wall_sec": metrics["training_wall_sec"],
                         "best_epoch": metrics["best_epoch"],
                         "checkpoint_sha256": sha(path), "vectors_sha256": sha(vector)})
    summary = {}
    for variant in cfg["modes"]:
        group = [row for row in rows if row["variant"] == variant]
        summary[variant] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                            "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                            "parameters": group[0]["trainable_parameters"]}
    paired = []
    for seed in cfg["seeds"]:
        group = {row["variant"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed, **{
            f"physical_minus_{other}_{metric}": group["physical"][field] - group[other][field]
            for other in ("original", "rank_matched_random", "physical_projector_uniform_pi")
            for metric, field in (("mse", "standardized_mse"), ("residual", "physical_residual_mean"))}})
    result = {"status": "GYPJ_HEAT_RANK3_FNO_V42_EVALUATED_EXPLORATORY",
              "rows": rows, "summary": summary, "paired": paired,
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "labels": sha(labels),
                                "label_quality": sha(HOLDOUT / "label_quality.json"),
                                "config": sha(CONFIG), "runner": sha(Path(__file__))}}
    (EVALUATION / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "train", "holdout", "evaluate"), required=True)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.phase == "prepare":
        result = prepare()
    elif args.phase == "train":
        if args.variant is None or args.seed is None:
            parser.error("train requires --variant and --seed")
        result = train(args.variant, args.seed, args.device)
    elif args.phase == "holdout":
        result = generate_holdout()
    else:
        result = evaluate()
    print(json.dumps({key: result[key] for key in
                      ("status", "best_validation_mse", "count", "summary") if key in result}, indent=2))


if __name__ == "__main__":
    main()
