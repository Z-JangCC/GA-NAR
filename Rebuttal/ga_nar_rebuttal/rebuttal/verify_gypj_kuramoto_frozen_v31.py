"""Validation-first replay of paired frozen-strong-DeepONet Kuramoto plugins."""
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
from rebuttal.run_gypj_kuramoto_frozen_v31 import (
    CONFIG, LOCK, PARENT, TARGET_AUDIT, TARGET_SUMMARY, make_adapter,
)
from rebuttal.verify_gypj_kuramoto_aligned_v29 import checkpoint as original_checkpoint
from rebuttal.generate_gypj_kuramoto_frozen_holdout_v31 import LOCK as HOLDOUT, OUTPUT as HOLDOUT_DIR

TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_FROZEN_V31"
VALIDATION = ROOT / "audits/gypj_kuramoto_frozen_v31_validation.json"
BANKS = (101, 202, 303)
SEEDS = (0, 1, 2)
MODES = ("original", "physics", "generic")


def chain(require_validation=False):
    cfg, lock, holdout, quality, targets = [json.loads(path.read_text()) for path in
        (CONFIG, LOCK, HOLDOUT, HOLDOUT_DIR / "label_quality.json", TARGET_AUDIT)]
    if (cfg["status"] != "PRESPECIFIED_GYPJ_KURAMOTO_FROZEN_STRONG_BACKBONE_AFTER_V30" or
            lock["status"] != "LOCKED_GYPJ_KURAMOTO_FROZEN_STRONG_BACKBONE_V31" or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["parent"] != sha(PARENT) or
            lock["source_hashes"]["target_audit"] != sha(TARGET_AUDIT) or
            targets["status"] != "PASS_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGET_REPLAY" or
            holdout["status"] != "LOCKED_GYPJ_KURAMOTO_FROZEN_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training"] != sha(LOCK) or
            quality["status"] != "GYPJ_KURAMOTO_FROZEN_PHYSICAL_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(HOLDOUT_DIR / "labels.npz") or
            any(quality["exact_input_overlaps"].values()) or
            lock["test_or_holdout_used_for_selection"]):
        raise ValueError("V31 source/holdout chain differs")
    if require_validation:
        validation = json.loads(VALIDATION.read_text())
        if (validation["status"] != "PASS_GYPJ_KURAMOTO_FROZEN_V31_VALIDATION_HOLDOUT_UNREAD" or
                validation["source_hashes"]["lock"] != sha(LOCK) or
                validation["source_hashes"]["holdout"] != sha(HOLDOUT)):
            raise ValueError("V31 validation-first rule differs")
    return lock


def vector_path(output, bank, mode, seed):
    return (output / "original" / str(seed) / "vectors.npz" if mode == "original"
            else output / str(bank) / mode / str(seed) / "vectors.npz")


def checkpoint(bank, mode, seed, raw, lock):
    if mode == "original":
        return original_checkpoint(bank, "original", seed, raw)
    folder = TRAINING / str(bank) / mode / str(seed)
    file = folder / "checkpoint.pt"
    metrics = json.loads((folder / "metrics.json").read_text())
    job, = (row for row in lock["jobs"] if row["bank"] == bank and row["seed"] == seed)
    if (metrics["status"] != "LOCKED_GYPJ_KURAMOTO_FROZEN_STRONG_BACKBONE_V31" or
            metrics["manifest_sha256"] != sha(LOCK) or
            metrics["checkpoint_sha256"] != sha(file) or
            metrics["backbone_checkpoint_sha256"] != job["backbone_checkpoint_sha256"] or
            metrics["trainable_parameters"] != job["adapter_trainable_parameters"] or
            metrics["test_or_holdout_used_for_selection"]):
        raise ValueError(f"V31 adapted checkpoint differs: {bank}/{mode}/{seed}")
    net, _, original_file = make_adapter(bank, mode, seed, raw, lock["config"]["adapter_scale"])
    if sha(original_file) != job["backbone_checkpoint_sha256"]:
        raise ValueError("V31 original checkpoint changed")
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    if state_sha(net.backbone.state_dict()) != job["backbone_state_sha256"]:
        raise ValueError("V31 frozen backbone changed within adapter")
    return net, metrics, file


def validate(output):
    if output.exists():
        raise FileExistsError(output)
    lock = chain()
    raw, _, _, _, _, _, _, _ = system_arrays("kuramoto64")
    val = raw["val"].astype(int)
    x = torch.as_tensor(((raw["q"][val] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32))
    y = torch.as_tensor(((raw["z"][val] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32))
    rows = []
    for bank in BANKS:
        for seed in SEEDS:
            for mode in MODES:
                net, metrics, file = checkpoint(bank, mode, seed, raw, lock)
                net.float().eval()
                with torch.no_grad():
                    score = float(np.mean([((net(x[i:i+256]) - y[i:i+256]).square().mean().item())
                                           for i in range(0, len(x), 256)]))
                if abs(score - metrics["best_validation_mse"]) > 2e-8:
                    raise ValueError(f"V31 validation replay differs: {bank}/{mode}/{seed}")
                rows.append({"bank": bank, "mode": mode, "seed": seed,
                             "validation_mse": score, "best_epoch": metrics["best_epoch"],
                             "trainable_parameters": metrics["trainable_parameters"],
                             "checkpoint_sha256": sha(file)})
    report = {"status": "PASS_GYPJ_KURAMOTO_FROZEN_V31_VALIDATION_HOLDOUT_UNREAD",
              "rows": rows, "bank_seed_model_rows": len(rows),
              "distinct_adapter_trainings": 18,
              "original_backbone_reused_across_banks": True,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "holdout": sha(HOLDOUT),
                                "quality": sha(HOLDOUT_DIR / "label_quality.json"),
                                "target_audit": sha(TARGET_AUDIT),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def context():
    raw, _, _, _, _, _, _, _ = system_arrays("kuramoto64")
    with np.load(HOLDOUT_DIR / "labels.npz", allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z - raw["z_mean"]) / raw["z_scale"]
    return raw, q, z, x, target


def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    lock = chain(require_validation=True)
    raw, q, z, x, target = context()
    physical = make_system("kuramoto64")
    output.mkdir(parents=True)
    rows, original_cache = [], {}
    for bank in BANKS:
        for seed in SEEDS:
            for mode in MODES:
                if mode == "original" and seed in original_cache:
                    rows.append({**original_cache[seed], "bank": bank})
                    continue
                net, metrics, file = checkpoint(bank, mode, seed, raw, lock)
                net.double().eval()
                with torch.no_grad():
                    prediction = np.concatenate([
                        net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                        for part in np.array_split(x, math.ceil(len(x) / 256))])
                state = prediction * raw["z_scale"] + raw["z_mean"]
                residual = np.asarray([np.linalg.norm(physical.residual(value, parameter)) /
                                       math.sqrt(physical.state_dimension)
                                       for value, parameter in zip(state, q)])
                vectors = vector_path(output, bank, mode, seed)
                vectors.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(vectors, prediction_std=prediction,
                                    physical_prediction=state, residual_per_sample=residual)
                row = {"bank": bank, "mode": mode, "seed": seed,
                       "standardized_mse": float(np.mean((prediction - target) ** 2)),
                       "physical_residual_mean": float(residual.mean()),
                       "trainable_parameters": metrics["trainable_parameters"],
                       "training_wall_sec": metrics["training_wall_sec"],
                       "checkpoint_sha256": sha(file), "vectors_sha256": sha(vectors)}
                rows.append(row)
                if mode == "original":
                    original_cache[seed] = row
    by_bank = {}
    for bank in BANKS:
        summaries = {}
        for mode in MODES:
            group = [row for row in rows if row["bank"] == bank and row["mode"] == mode]
            summaries[mode] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                               "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
                               "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                               "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                               "trainable_parameters": group[0]["trainable_parameters"]}
        paired = []
        for seed in SEEDS:
            group = {row["mode"]: row for row in rows if row["bank"] == bank and row["seed"] == seed}
            paired.append({"seed": seed,
                           "physics_minus_original_mse": group["physics"]["standardized_mse"] - group["original"]["standardized_mse"],
                           "physics_minus_generic_mse": group["physics"]["standardized_mse"] - group["generic"]["standardized_mse"],
                           "physics_minus_generic_residual": group["physics"]["physical_residual_mean"] - group["generic"]["physical_residual_mean"]})
        by_bank[str(bank)] = {"summaries": summaries, "paired": paired,
                             "mse_wins_vs_original": sum(row["physics_minus_original_mse"] < 0 for row in paired),
                             "mse_wins_vs_generic": sum(row["physics_minus_generic_mse"] < 0 for row in paired),
                             "residual_wins_vs_generic": sum(row["physics_minus_generic_residual"] < 0 for row in paired)}
    report = {"status": "GYPJ_KURAMOTO_FROZEN_V31_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "by_bank": by_bank,
              "bank_seed_model_rows": len(rows), "distinct_adapter_trainings": 18,
              "original_backbone_reused_across_banks": True,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "holdout": sha(HOLDOUT),
                                "labels": sha(HOLDOUT_DIR / "labels.npz"),
                                "validation": sha(VALIDATION),
                                "target_summary": sha(TARGET_SUMMARY),
                                "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def replay(evaluation, output, table):
    if output.exists() or table.exists():
        raise FileExistsError("V31 replay output exists")
    lock = chain(require_validation=True)
    summary_file = evaluation / "summary.json"
    summary = json.loads(summary_file.read_text())
    if (summary["status"] != "GYPJ_KURAMOTO_FROZEN_V31_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            summary["source_hashes"]["holdout"] != sha(HOLDOUT) or
            summary["source_hashes"]["validation"] != sha(VALIDATION) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("V31 evaluated source differs")
    raw, q, z, x, target = context()
    physical = make_system("kuramoto64")
    rows = []
    for expected in summary["rows"]:
        bank, mode, seed = expected["bank"], expected["mode"], expected["seed"]
        net, _, file = checkpoint(bank, mode, seed, raw, lock)
        vectors = vector_path(evaluation, bank, mode, seed)
        if expected["checkpoint_sha256"] != sha(file) or expected["vectors_sha256"] != sha(vectors):
            raise ValueError("V31 checkpoint/vector changed")
        with np.load(vectors, allow_pickle=False) as saved:
            prediction, state, residual = (saved[key] for key in
                                           ("prediction_std", "physical_prediction", "residual_per_sample"))
        if prediction.shape != target.shape or state.shape != z.shape or residual.shape != (len(q),):
            raise ValueError("V31 vector shape differs")
        spots = [0, len(q) // 2, len(q) - 1]
        net.double().eval()
        with torch.no_grad():
            fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
        errors = [float(np.max(np.abs(fresh - prediction[spots]))),
                  float(np.max(np.abs(state - (prediction * raw["z_scale"] + raw["z_mean"])))),
                  max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                    math.sqrt(physical.state_dimension)) - residual[i]) for i in spots)]
        mse, residual_mean = float(np.mean((prediction - target) ** 2)), float(residual.mean())
        if (max(errors) > 2e-8 or abs(mse - expected["standardized_mse"]) > 1e-12 or
                abs(residual_mean - expected["physical_residual_mean"]) > 1e-12):
            raise ValueError(f"V31 holdout replay differs: {bank}/{mode}/{seed}")
        rows.append({"bank": bank, "mode": mode, "seed": seed,
                     "standardized_mse": mse, "physical_residual_mean": residual_mean,
                     "trainable_parameters": expected["trainable_parameters"],
                     "checkpoint_sha256": sha(file), "vectors_sha256": sha(vectors)})
    if len(rows) != 27:
        raise ValueError("V31 bank matrix incomplete")
    fields = tuple(rows[0])
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_GYPJ_KURAMOTO_FROZEN_V31_HOLDOUT_REPLAY_EXPLORATORY",
              "bank_seed_model_rows": len(rows), "distinct_adapter_trainings": 18,
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "holdout": sha(HOLDOUT),
                                "labels": sha(HOLDOUT_DIR / "labels.npz"),
                                "validation": sha(VALIDATION),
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
    print(json.dumps({key: result[key] for key in
                      ("status", "bank_seed_model_rows", "by_bank") if key in result}, indent=2))


if __name__ == "__main__":
    main()
