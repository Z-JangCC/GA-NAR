"""Validation-first and holdout replay for the revised exact-rank5 PINN cohort."""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.run_gypj_pinn_exact_rank5_v22 import (
    CONFIG, LOCK, ORIGINAL, PARENT, backbone_state, model, targets,
)

HOLDOUT = ROOT / "configs/gypj_e06_pinn_exact_rank5_holdout_locked_v22.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_HOLDOUT_V22/labels.npz"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_V22"
VALIDATION = ROOT / "audits/gypj_e06_pinn_exact_rank5_v22_validation.json"
MODES = ("original", "physical_exact5", "random_exact5")


def chain(require_validation=False):
    lock, parent, holdout, quality = [json.loads(path.read_text()) for path in
                                      (LOCK, PARENT, HOLDOUT, LABELS.with_name("label_quality.json"))]
    if (lock["status"] != "LOCKED_GYPJ_PINN_EXACT_RANK5_V22" or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["parent"] != sha(PARENT) or
            holdout["status"] != "LOCKED_GYPJ_PINN_EXACT_RANK5_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(LOCK) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values()) or
            lock["test_or_holdout_used_for_selection"]):
        raise ValueError("PINN revised source/holdout chain differs")
    if require_validation:
        validation = json.loads(VALIDATION.read_text())
        if (validation["status"] != "PASS_GYPJ_PINN_EXACT_RANK5_V22_VALIDATION_HOLDOUT_UNREAD" or
                validation["source_hashes"]["lock"] != sha(LOCK) or
                validation["source_hashes"]["holdout"] != sha(HOLDOUT)):
            raise ValueError("PINN revised validation-first rule differs")
    return lock, parent


def artifact(mode, seed):
    if mode == "original":
        return PARENT, ORIGINAL / str(seed)
    return LOCK, TRAINING / mode / str(seed)


def build_model(mode, seed, legacy_projector, scale):
    projector = (legacy_projector if mode == "original" else targets(mode, seed)[4])
    return model(mode, seed, projector, scale)


def checkpoint(mode, seed, legacy_projector, scale):
    manifest, folder = artifact(mode, seed)
    file = folder / "checkpoint.pt"
    metrics = json.loads((folder / "metrics.json").read_text())
    if (metrics["manifest_sha256"] != sha(manifest) or
            metrics["checkpoint_sha256"] != sha(file) or
            metrics["test_or_holdout_used_for_selection"]):
        raise ValueError(f"PINN revised checkpoint changed: {mode}/{seed}")
    net = build_model(mode, seed, legacy_projector, scale)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    return net, metrics, file


def validate(output):
    if output.exists():
        raise FileExistsError(output)
    lock, parent = chain()
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    val = raw["val"].astype(int)
    x = torch.as_tensor(((raw["q"][val] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32))
    y = torch.as_tensor(((raw["z"][val] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32))
    rows = []
    for seed in (0, 1, 2):
        job, = (row for row in lock["jobs"] if row["seed"] == seed)
        parent_job, = (row for row in parent["jobs"] if row["seed"] == seed)
        for mode in MODES:
            net, metrics, file = checkpoint(mode, seed, projector, lock["config"]["adapter_scale"])
            initial = build_model(mode, seed, projector, lock["config"]["adapter_scale"])
            expected_parameters = (job["original_parameters"] if mode == "original"
                                   else job["augmented_parameters"])
            if (state_sha(backbone_state(initial)) != parent_job["initial_backbone_sha256"] or
                    metrics["trainable_parameters"] != expected_parameters or
                    metrics["extra_residual_calls"] != lock["config"]["residual_evaluations_per_seed"]):
                raise ValueError("PINN revised initialization/capacity/residual calls differ")
            net.float().eval()
            with torch.no_grad():
                score = float(np.mean([((net(x[i:i+256]) - y[i:i+256]).square().mean().item())
                                       for i in range(0, len(x), 256)]))
            if abs(score - metrics["best_validation_mse"]) > 2e-8:
                raise ValueError(f"PINN revised validation replay differs: {mode}/{seed}")
            rows.append({"mode": mode, "seed": seed, "validation_mse": score,
                         "best_epoch": metrics["best_epoch"],
                         "trainable_parameters": expected_parameters,
                         "extra_residual_calls": metrics["extra_residual_calls"],
                         "checkpoint_sha256": sha(file)})
    report = {"status": "PASS_GYPJ_PINN_EXACT_RANK5_V22_VALIDATION_HOLDOUT_UNREAD",
              "jobs": len(rows), "rows": rows,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "parent": sha(PARENT),
                                "holdout": sha(HOLDOUT),
                                "quality": sha(LABELS.with_name("label_quality.json")),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    lock, _ = chain(require_validation=True)
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    output.mkdir(parents=True)
    rows = []
    for seed in (0, 1, 2):
        for mode in MODES:
            net, metrics, file = checkpoint(mode, seed, projector, lock["config"]["adapter_scale"])
            net.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                    for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = np.empty_like(z)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
            state[:, removed] = raw["fixed_output_values"]
            residual = np.asarray([np.linalg.norm(physical.residual(value, parameter)) /
                                   math.sqrt(physical.state_dimension)
                                   for value, parameter in zip(state, q)])
            folder = output / mode / str(seed)
            folder.mkdir(parents=True)
            vectors = folder / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"mode": mode, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "extra_residual_calls": metrics["extra_residual_calls"],
                         "checkpoint_sha256": sha(file), "vectors_sha256": sha(vectors)})
    summaries = {}
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        summaries[mode] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                           "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
                           "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                           "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                           "trainable_parameters": group[0]["trainable_parameters"],
                           "extra_residual_calls": group[0]["extra_residual_calls"]}
    paired = []
    for seed in (0, 1, 2):
        group = {row["mode"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed,
                       "physical_minus_original_mse": group["physical_exact5"]["standardized_mse"] - group["original"]["standardized_mse"],
                       "physical_minus_random_mse": group["physical_exact5"]["standardized_mse"] - group["random_exact5"]["standardized_mse"],
                       "physical_minus_random_residual": group["physical_exact5"]["physical_residual_mean"] - group["random_exact5"]["physical_residual_mean"]})
    report = {"status": "GYPJ_PINN_EXACT_RANK5_V22_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries,
              "paired": paired, "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "parent": sha(PARENT),
                                "holdout": sha(HOLDOUT), "labels": sha(LABELS),
                                "validation": sha(VALIDATION), "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def replay(evaluation, output, table):
    if output.exists() or table.exists():
        raise FileExistsError("PINN revised replay output exists")
    lock, _ = chain(require_validation=True)
    summary_file = evaluation / "summary.json"
    summary = json.loads(summary_file.read_text())
    if (summary["status"] != "GYPJ_PINN_EXACT_RANK5_V22_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            summary["source_hashes"]["labels"] != sha(LABELS) or
            summary["source_hashes"]["validation"] != sha(VALIDATION)):
        raise ValueError("PINN revised evaluated source changed")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    rows = []
    for seed in (0, 1, 2):
        for mode in MODES:
            expected, = (row for row in summary["rows"] if row["mode"] == mode and row["seed"] == seed)
            net, metrics, file = checkpoint(mode, seed, projector, lock["config"]["adapter_scale"])
            vectors = evaluation / mode / str(seed) / "vectors.npz"
            if (expected["checkpoint_sha256"] != sha(file) or
                    expected["vectors_sha256"] != sha(vectors) or
                    metrics["extra_residual_calls"] != lock["config"]["residual_evaluations_per_seed"]):
                raise ValueError("PINN revised checkpoint/vector changed")
            with np.load(vectors, allow_pickle=False) as saved:
                prediction, state, residual = (saved[key] for key in
                                               ("prediction_std", "physical_prediction", "residual_per_sample"))
            if prediction.shape != target.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError("PINN revised vector shape differs")
            spots = [0, len(q) // 2, len(q) - 1]
            net.double().eval()
            with torch.no_grad():
                fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
            errors = [float(np.max(np.abs(fresh - prediction[spots]))),
                      float(np.max(np.abs(state[:, retained] -
                                          (prediction * raw["z_scale"] + raw["z_mean"])))),
                      float(np.max(np.abs(state[:, removed] - raw["fixed_output_values"]))),
                      max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                        math.sqrt(physical.state_dimension)) - residual[i]) for i in spots)]
            mse, residual_mean = float(np.mean((prediction - target) ** 2)), float(residual.mean())
            if (max(errors) > 2e-8 or
                    abs(mse - expected["standardized_mse"]) > 1e-12 or
                    abs(residual_mean - expected["physical_residual_mean"]) > 1e-12):
                raise ValueError(f"PINN revised replay differs: {mode}/{seed}")
            rows.append({"seed": seed, "mode": mode, "standardized_mse": mse,
                         "physical_residual_mean": residual_mean,
                         "trainable_parameters": expected["trainable_parameters"],
                         "extra_residual_calls": expected["extra_residual_calls"],
                         "checkpoint_sha256": sha(file), "vectors_sha256": sha(vectors)})
    fields = tuple(rows[0])
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_GYPJ_PINN_EXACT_RANK5_V22_HOLDOUT_REPLAY_EXPLORATORY",
              "jobs": len(rows), "holdout_count": len(q),
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "holdout": sha(HOLDOUT),
                                "labels": sha(LABELS), "validation": sha(VALIDATION),
                                "evaluation": sha(summary_file), "table": sha(table),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("validation", "evaluate", "replay"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    if args.phase == "validation":
        result = validate(args.out.resolve())
    elif args.phase == "evaluate":
        result = evaluate(args.out.resolve())
    else:
        if args.evaluation is None or args.table is None:
            parser.error("--evaluation and --table required")
        result = replay(args.evaluation.resolve(), args.out.resolve(), args.table.resolve())
    print(json.dumps({key: result[key] for key in ("status", "jobs", "summaries", "paired")
                      if key in result}, indent=2))


if __name__ == "__main__":
    main()
