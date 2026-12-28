"""Prelocked third IEEE solver holdout for all PINN and capacity arms."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.confirm_gypj_three_system_v56 import row_hashes, state_from_prediction
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_pinn_capacity_control_v34 import (
    LOCK as CAPACITY_LOCK, model as capacity_model, targets as capacity_targets,
)
from rebuttal.verify_gypj_pinn_exact_rank5_v22 import (
    LOCK as PINN_LOCK, checkpoint as pinn_checkpoint,
)

CONFIG = ROOT / "configs/gypj_pinn_frozen_confirm_v57.json"
LOCK = ROOT / "configs/gypj_pinn_frozen_confirm_locked_v57.json"
RUN = ROOT / "rebuttal_runs/E06_GYPJ_PINN_CONFIRM_V57"
AUDIT = ROOT / "audits/gypj_pinn_v57_replay.json"
PRIOR = ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_CONFIRM_EVAL_V23/summary.json"
CAPACITY_AUDIT = ROOT / "audits/gypj_pinn_capacity_control_v34_holdout.json"
CAPACITY_RUN = ROOT / "rebuttal_runs/E06_GYPJ_PINN_CAPACITY_CONTROL_V34/capacity_matched_no_geometry"
SOURCES = {
    "pinn_lock": PINN_LOCK,
    "capacity_lock": CAPACITY_LOCK,
    "prior": PRIOR,
    "capacity_audit": CAPACITY_AUDIT,
    "pinn_loader": ROOT / "rebuttal/verify_gypj_pinn_exact_rank5_v22.py",
    "capacity_loader": ROOT / "rebuttal/run_gypj_pinn_capacity_control_v34.py",
    "network": ROOT / "rebuttal/independent_pinn_ieee_v10.py",
    "v56_helpers": ROOT / "rebuttal/confirm_gypj_three_system_v56.py",
}


def config():
    cfg = json.loads(CONFIG.read_text())
    if (cfg["status"] != "PRESPECIFIED_GYPJ_PINN_V57_BEFORE_NEW_HOLDOUT_GENERATION" or
            cfg["trained_seeds"] != [0, 1, 2] or cfg["count"] != 1000 or
            cfg["variants"] != ["original", "physical_exact5", "random_exact5",
                                "capacity_matched_no_geometry"] or
            cfg["model_retraining_or_reselection"] or
            cfg["test_or_holdout_used_for_selection"] or
            not cfg["all_arms_and_seeds_required"]):
        raise ValueError("V57 PINN protocol differs")
    return cfg


def checkpoint(variant, seed, projector, scale):
    if variant != "capacity_matched_no_geometry":
        return pinn_checkpoint(variant, seed, projector, scale)
    folder = CAPACITY_RUN / str(seed)
    file = folder / "checkpoint.pt"
    metrics = json.loads((folder / "metrics.json").read_text())
    lock = json.loads(CAPACITY_LOCK.read_text())
    if (metrics["manifest_sha256"] != sha(CAPACITY_LOCK) or
            metrics["checkpoint_sha256"] != sha(file) or
            metrics["test_or_holdout_used_for_selection"] or
            metrics["extra_residual_calls"] != lock["config"]["residual_evaluations_per_seed"]):
        raise ValueError(f"V57 capacity checkpoint differs: {seed}")
    current = capacity_targets(variant, seed)[4]
    net = capacity_model(variant, seed, current, scale)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    return net, metrics, file


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = config()
    if (json.loads(PRIOR.read_text())["status"] !=
            "GYPJ_PINN_EXACT_RANK5_V23_FROZEN_CONFIRMATION_EVALUATED" or
            json.loads(CAPACITY_AUDIT.read_text())["status"] !=
            "PASS_GYPJ_PINN_CAPACITY_MATCHED_NO_GEOMETRY_V34_HOLDOUT_REPLAY"):
        raise ValueError("V57 previous PINN results differ")
    raw, _, _, _, projector, dataset, _, _ = system_arrays("ieee118_acpf")
    scale = json.loads(PINN_LOCK.read_text())["config"]["adapter_scale"]
    records = []
    for seed in cfg["trained_seeds"]:
        capacities = {}
        for variant in cfg["variants"]:
            _, metrics, file = checkpoint(variant, seed, projector, scale)
            capacities[variant] = metrics["trainable_parameters"]
            records.append({"variant": variant, "seed": seed,
                            "checkpoint_sha256": sha(file),
                            "trainable_parameters": metrics["trainable_parameters"],
                            "extra_residual_calls": metrics["extra_residual_calls"],
                            "best_epoch": metrics["best_epoch"]})
        if len({capacities[variant] for variant in cfg["variants"][1:]}) != 1:
            raise ValueError(f"V57 PINN adapter capacity differs: {seed}")
    paths = {"config": CONFIG, "runner": Path(__file__), "dataset": dataset, **SOURCES}
    lock = {"status": "LOCKED_GYPJ_PINN_V57_FROZEN_MODELS_HOLDOUT_UNREAD",
            "config": cfg, "records": records,
            "source_hashes": {key: sha(path) for key, path in paths.items()},
            "model_evaluation_started": False,
            "test_or_holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def checked_lock():
    cfg = config()
    lock = json.loads(LOCK.read_text())
    dataset = system_arrays("ieee118_acpf")[5]
    paths = {"config": CONFIG, "runner": Path(__file__), "dataset": dataset, **SOURCES}
    if (lock["status"] != "LOCKED_GYPJ_PINN_V57_FROZEN_MODELS_HOLDOUT_UNREAD" or
            lock["config"] != cfg or len(lock["records"]) != 12 or
            lock["model_evaluation_started"] or lock["test_or_holdout_used_for_selection"] or
            any(lock["source_hashes"][key] != sha(path) for key, path in paths.items())):
        raise ValueError("V57 frozen source lock differs")
    return cfg, lock


def generate():
    cfg, lock = checked_lock()
    if RUN.exists():
        raise FileExistsError(RUN)
    rng = np.random.default_rng(cfg["seed"])
    scale = rng.uniform(.85, 1.15, (cfg["count"], 1))
    q = scale * (1 + rng.uniform(-.05, .05, (cfg["count"], 99)))
    with ProcessPoolExecutor(max_workers=8) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
                      [("ieee118_acpf", part) for part in np.array_split(q, 8)])))
    physical = make_system("ieee118_acpf")
    residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                           math.sqrt(physical.state_dimension)
                           for state, parameter in zip(z, q)])
    if (z.shape != (cfg["count"], physical.state_dimension) or
            not np.isfinite(z).all() or not np.isfinite(residual).all() or
            residual.max() > cfg["physical_label_residual_max"]):
        raise ValueError("V57 physical solver labels invalid")
    raw, _, _, _, _, _, _, _ = system_arrays("ieee118_acpf")
    fresh = row_hashes(q)
    overlap = {part: len(fresh & row_hashes(raw["q"][raw[part].astype(int)]))
               for part in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 99:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError("V57 holdout input overlap")
    RUN.mkdir(parents=True)
    labels = RUN / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    quality = {"status": "PASS_GYPJ_PINN_V57_REAL_SOLVER_LABELS_UNEVALUATED",
               "count": len(q), "max_physical_label_residual": float(residual.max()),
               "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
               "lock_sha256": sha(LOCK), "model_evaluation_started": False}
    (RUN / "label_quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return quality


def holdout():
    quality = json.loads((RUN / "label_quality.json").read_text())
    labels = RUN / "labels.npz"
    if (quality["status"] != "PASS_GYPJ_PINN_V57_REAL_SOLVER_LABELS_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or
            quality["lock_sha256"] != sha(LOCK) or
            any(quality["exact_input_overlaps"].values()) or
            quality["model_evaluation_started"]):
        raise ValueError("V57 label provenance differs")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z[:, raw["retained_output_indices"].astype(int)] - raw["z_mean"]) / raw["z_scale"]
    return raw, projector, q, z, x, y


def summarize(cfg, rows):
    means = {variant: {metric: statistics.mean(row[field] for row in rows
                                            if row["variant"] == variant)
                       for metric, field in (("mse", "standardized_mse"),
                                             ("residual", "physical_residual_mean"))}
             for variant in cfg["variants"]}
    paired = {variant: {metric: [
        next(row[field] for row in rows if row["variant"] == "physical_exact5" and row["seed"] == seed)
        - next(row[field] for row in rows if row["variant"] == variant and row["seed"] == seed)
        for seed in cfg["trained_seeds"]]
        for metric, field in (("mse", "standardized_mse"),
                              ("residual", "physical_residual_mean"))}
        for variant in cfg["variants"] if variant != "physical_exact5"}
    wins = {variant: {metric: sum(value < 0 for value in differences[metric])
                      for metric in ("mse", "residual")}
            for variant, differences in paired.items()}
    passed = all(means["physical_exact5"]["mse"] < means[variant]["mse"] and
                 wins[variant]["mse"] >= 2 for variant in paired)
    return means, paired, wins, passed


def evaluate():
    cfg, lock = checked_lock()
    raw, projector, q, z, x, y = holdout()
    folder = RUN / "evaluation"
    if folder.exists():
        raise FileExistsError(folder)
    scale = json.loads(PINN_LOCK.read_text())["config"]["adapter_scale"]
    frozen = {(row["variant"], row["seed"]): row for row in lock["records"]}
    physical = make_system("ieee118_acpf")
    torch.set_num_threads(4)
    rows = []
    for seed in cfg["trained_seeds"]:
        for variant in cfg["variants"]:
            net, metrics, file = checkpoint(variant, seed, projector, scale)
            record = frozen[(variant, seed)]
            if (sha(file) != record["checkpoint_sha256"] or
                    metrics["trainable_parameters"] != record["trainable_parameters"] or
                    metrics["extra_residual_calls"] != record["extra_residual_calls"] or
                    metrics["best_epoch"] != record["best_epoch"]):
                raise ValueError(f"V57 PINN checkpoint changed: {variant}/{seed}")
            net.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                             for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = state_from_prediction("ieee118_acpf", prediction, z, raw)
            residual = np.asarray([np.linalg.norm(physical.residual(value, parameter)) /
                                   math.sqrt(physical.state_dimension)
                                   for value, parameter in zip(state, q)])
            vector = folder / variant / str(seed) / "vectors.npz"
            vector.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(vector, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"variant": variant, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "extra_residual_calls": metrics["extra_residual_calls"],
                         "checkpoint_sha256": sha(file), "vectors_sha256": sha(vector)})
    means, paired, wins, passed = summarize(cfg, rows)
    result = {"status": "GYPJ_PINN_V57_ALL_FROZEN_ARMS_EVALUATED",
              "rows": rows, "means": means,
              "physical_minus_comparator_by_seed": paired,
              "physical_paired_wins": wins,
              "prospective_complete_capacity_rule_pass": passed,
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_final_method_or_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "labels": sha(RUN / "labels.npz"),
                                "code": sha(Path(__file__))}}
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def replay():
    cfg, lock = checked_lock()
    raw, projector, q, z, x, y = holdout()
    summary_file = RUN / "evaluation/summary.json"
    summary = json.loads(summary_file.read_text())
    if AUDIT.exists():
        raise FileExistsError(AUDIT)
    if (summary["status"] != "GYPJ_PINN_V57_ALL_FROZEN_ARMS_EVALUATED" or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            summary["source_hashes"]["labels"] != sha(RUN / "labels.npz") or
            summary["source_hashes"]["code"] != sha(Path(__file__))):
        raise ValueError("V57 evaluation chain differs")
    scale = json.loads(PINN_LOCK.read_text())["config"]["adapter_scale"]
    physical = make_system("ieee118_acpf")
    torch.set_num_threads(4)
    rows = []
    for row in summary["rows"]:
        variant, seed = row["variant"], row["seed"]
        net, metrics, file = checkpoint(variant, seed, projector, scale)
        vector = RUN / "evaluation" / variant / str(seed) / "vectors.npz"
        if sha(file) != row["checkpoint_sha256"] or sha(vector) != row["vectors_sha256"]:
            raise ValueError(f"V57 PINN vector changed: {variant}/{seed}")
        with np.load(vector, allow_pickle=False) as saved:
            prediction, state, residual = (saved[key] for key in
                ("prediction_std", "physical_prediction", "residual_per_sample"))
        if prediction.shape != y.shape or state.shape != z.shape or residual.shape != (len(q),):
            raise ValueError(f"V57 PINN vector shape differs: {variant}/{seed}")
        spots = [0, len(q) // 2, len(q) - 1]
        net.double().eval()
        with torch.no_grad():
            fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
        expected_state = state_from_prediction("ieee118_acpf", prediction, z, raw)
        errors = [float(np.max(np.abs(fresh - prediction[spots]))),
                  float(np.max(np.abs(state - expected_state))),
                  max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                math.sqrt(physical.state_dimension)) - residual[i]) for i in spots)]
        mse, residual_mean = float(np.mean((prediction - y) ** 2)), float(residual.mean())
        if (max(errors) > 2e-8 or
                abs(mse - row["standardized_mse"]) > 1e-12 or
                abs(residual_mean - row["physical_residual_mean"]) > 1e-12):
            raise ValueError(f"V57 PINN replay differs: {variant}/{seed}")
        rows.append({"variant": variant, "seed": seed,
                     "standardized_mse": mse, "physical_residual_mean": residual_mean,
                     "max_replay_error": max(errors)})
    means, paired, wins, passed = summarize(cfg, rows)
    if (any(abs(means[v][metric] - summary["means"][v][metric]) > 1e-12
            for v in means for metric in ("mse", "residual")) or
            wins != summary["physical_paired_wins"] or
            passed != summary["prospective_complete_capacity_rule_pass"]):
        raise ValueError("V57 PINN summary differs")
    result = {"status": "PASS_GYPJ_PINN_V57_ALL_ARMS_INDEPENDENT_REPLAY",
              "jobs": len(rows), "max_replay_error": max(r["max_replay_error"] for r in rows),
              "means": means, "physical_paired_wins": wins,
              "prospective_complete_capacity_rule_pass": passed,
              "source_hashes": {"config": sha(CONFIG), "lock": sha(LOCK),
                                "labels": sha(RUN / "labels.npz"),
                                "evaluation": sha(summary_file), "verifier": sha(Path(__file__))},
              "submitted_final_method_or_appendix_j_certified": False}
    AUDIT.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "generate", "evaluate", "replay"), required=True)
    args = parser.parse_args()
    result = {"prepare": prepare, "generate": generate,
              "evaluate": evaluate, "replay": replay}[args.phase]()
    print(json.dumps({key: result[key] for key in
                      ("status", "count", "jobs", "means", "physical_paired_wins",
                       "prospective_complete_capacity_rule_pass") if key in result}, indent=2))


if __name__ == "__main__":
    main()
