"""Replay three-bank same-FNO validation, solver holdout, and saved vectors."""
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
from rebuttal.run_e06_joint_operator import ROOT, initial_backbone, sha, state_sha, system_arrays
from rebuttal.run_gypj_heat_aligned_v27 import (
    COHORT_LOCK, CONFIG, ORIGINAL, PARENT, TARGET_AUDIT, TARGET_SUMMARY,
    manifest_path, model, target_arrays, target_path,
)
from rebuttal.generate_gypj_heat_aligned_holdout_v27 import LOCK as HOLDOUT, OUTPUT as HOLDOUT_DIR

TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_ALIGNED_V27"
VALIDATION = ROOT / "audits/gypj_heat_aligned_v27_validation.json"
MODES = ("original", "physics", "generic")
BANKS = (101, 202, 303)
SEEDS = (0, 1, 2)


def chain(require_validation=False):
    config, cohort, holdout, quality, target_audit, target_summary = [json.loads(path.read_text()) for path in
        (CONFIG, COHORT_LOCK, HOLDOUT, HOLDOUT_DIR / "label_quality.json", TARGET_AUDIT, TARGET_SUMMARY)]
    if (config["status"] != "PRESPECIFIED_GYPJ_HEAT_FNO_ALIGNED_RANDOM_ALL_THREE_BANKS_V27" or
            cohort["status"] != "LOCKED_GYPJ_HEAT_FNO_ALIGNED_ALL_BANKS_V27" or
            cohort["config_sha256"] != sha(CONFIG) or
            cohort["target_summary_sha256"] != sha(TARGET_SUMMARY) or
            target_audit["status"] != "PASS_27_MATCHED_ACTIVE_HEAT_ATTRIBUTION_REPLAYS_EXPLORATORY" or
            target_summary["status"] != "ABOK_Q2_ATTRIBUTION_TARGETS_COMPLETE" or
            holdout["status"] != "LOCKED_GYPJ_HEAT_FNO_ALIGNED_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["cohort"] != sha(COHORT_LOCK) or
            quality["status"] != "GYPJ_HEAT_ALIGNED_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(HOLDOUT_DIR / "labels.npz") or
            any(quality["exact_input_overlaps"].values()) or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("Heat aligned source/holdout chain differs")
    for record in cohort["bank_records"]:
        bank = record["bank"]
        if (record["manifest_sha256"] != sha(manifest_path(bank)) or
                record["target_physical_sha256"] != sha(target_path(bank, "physics")) or
                record["target_random_sha256"] != sha(target_path(bank, "generic"))):
            raise ValueError(f"Heat aligned bank source changed: {bank}")
    if require_validation:
        validation = json.loads(VALIDATION.read_text())
        if (validation["status"] != "PASS_GYPJ_HEAT_ALIGNED_V27_VALIDATION_HOLDOUT_UNREAD" or
                validation["source_hashes"]["cohort"] != sha(COHORT_LOCK) or
                validation["source_hashes"]["holdout"] != sha(HOLDOUT)):
            raise ValueError("Heat aligned validation-first rule differs")
    return config, cohort


def artifact(bank, mode, seed):
    if mode == "original":
        return PARENT, ORIGINAL / str(seed)
    return manifest_path(bank), TRAINING / str(bank) / "nonlinear_heat_fem" / mode / str(seed)


def network(bank, mode, seed, raw):
    if mode == "original":
        return initial_backbone("nonlinear_heat_fem", seed, raw)
    _, _, _, _, projector = target_arrays(bank, mode)
    return model(mode, seed, raw, projector)


def checkpoint(bank, mode, seed, raw):
    manifest_path_, folder = artifact(bank, mode, seed)
    file = folder / "checkpoint.pt"
    metrics = json.loads((folder / "metrics.json").read_text())
    if (metrics["status"] != "E06_JOINT_OPERATOR_TRAINED_HOLDOUT_UNREAD_EXPLORATORY" or
            metrics["checkpoint_sha256"] != sha(file) or
            metrics["manifest_sha256"] != sha(manifest_path_) or
            metrics["test_or_holdout_used_for_selection"]):
        raise ValueError(f"Heat aligned checkpoint changed: {bank}/{mode}/{seed}")
    net = network(bank, mode, seed, raw)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    return net, metrics, file


def validate(output):
    if output.exists():
        raise FileExistsError(output)
    chain()
    parent = json.loads(PARENT.read_text())
    raw, _, _, _, _, _, _, _ = system_arrays("nonlinear_heat_fem")
    val = raw["val"].astype(int)
    x = torch.as_tensor(((raw["q"][val] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32))
    y = torch.as_tensor(((raw["z"][val] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32))
    rows = []
    for seed in SEEDS:
        parent_job, = (row for row in parent["jobs"] if row["system"] == "nonlinear_heat_fem"
                       and row["seed"] == seed)
        for bank in BANKS:
            manifest = json.loads(manifest_path(bank).read_text())
            for mode in MODES:
                if mode != "original" and manifest["v27_targets_sha256"][mode] != sha(target_path(bank, mode)):
                    raise ValueError("Heat aligned target changed")
                net, metrics, file = checkpoint(bank, mode, seed, raw)
                initial = network(bank, mode, seed, raw)
                initial_backbone_ = initial if mode == "original" else initial.backbone
                expected_parameters = (parent_job["baseline_trainable_parameters"] +
                                       (0 if mode == "original" else parent_job["adapter_trainable_parameters"]))
                if (state_sha(initial_backbone_.state_dict()) != parent_job["initial_backbone_state_sha256"] or
                        metrics["trainable_parameters"] != expected_parameters or
                        metrics["initial_backbone_state_sha256"] != parent_job["initial_backbone_state_sha256"]):
                    raise ValueError(f"Heat aligned backbone/capacity differs: {bank}/{mode}/{seed}")
                net.float().eval()
                with torch.no_grad():
                    score = float(np.mean([((net(x[i:i+256]) - y[i:i+256]).square().mean().item())
                                           for i in range(0, len(x), 256)]))
                if abs(score - metrics["best_validation_mse"]) > 2e-8:
                    raise ValueError(f"Heat aligned validation replay differs: {bank}/{mode}/{seed}")
                rows.append({"bank": bank, "mode": mode, "seed": seed,
                             "validation_mse": score, "best_epoch": metrics["best_epoch"],
                             "trainable_parameters": expected_parameters,
                             "checkpoint_sha256": sha(file)})
    report = {"status": "PASS_GYPJ_HEAT_ALIGNED_V27_VALIDATION_HOLDOUT_UNREAD",
              "rows": rows, "bank_seed_model_rows": len(rows),
              "distinct_training_jobs": 3 + 3 * 2 * 3,
              "original_backbone_reused_across_banks": True,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"cohort": sha(COHORT_LOCK), "holdout": sha(HOLDOUT),
                                "quality": sha(HOLDOUT_DIR / "label_quality.json"),
                                "targets": sha(TARGET_SUMMARY),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def context():
    raw, _, _, _, _, _, _, _ = system_arrays("nonlinear_heat_fem")
    with np.load(HOLDOUT_DIR / "labels.npz", allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z - raw["z_mean"]) / raw["z_scale"]
    return raw, q, z, x, target


def vector_path(output, bank, mode, seed):
    return (output / "original" / str(seed) / "vectors.npz" if mode == "original"
            else output / str(bank) / mode / str(seed) / "vectors.npz")


def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    chain(require_validation=True)
    raw, q, z, x, target = context()
    physical = make_system("nonlinear_heat_fem")
    output.mkdir(parents=True)
    rows = []
    original_cache = {}
    for bank in BANKS:
        for seed in SEEDS:
            for mode in MODES:
                if mode == "original" and seed in original_cache:
                    rows.append({**original_cache[seed], "bank": bank})
                    continue
                net, metrics, file = checkpoint(bank, mode, seed, raw)
                net.double().eval()
                with torch.no_grad():
                    prediction = np.concatenate([
                        net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                        for part in np.array_split(x, math.ceil(len(x) / 256))])
                state = prediction * raw["z_scale"] + raw["z_mean"]
                residual = np.asarray([np.linalg.norm(physical.residual(value, parameter)) /
                                       math.sqrt(physical.state_dimension)
                                       for value, parameter in zip(state, q)])
                if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
                    raise ValueError("Heat aligned nonfinite prediction/residual")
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
        by_mode = {}
        for mode in MODES:
            group = [row for row in rows if row["bank"] == bank and row["mode"] == mode]
            by_mode[mode] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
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
        by_bank[str(bank)] = {"summaries": by_mode, "paired": paired,
                             "mse_wins_vs_original": sum(row["physics_minus_original_mse"] < 0 for row in paired),
                             "mse_wins_vs_generic": sum(row["physics_minus_generic_mse"] < 0 for row in paired),
                             "residual_wins_vs_generic": sum(row["physics_minus_generic_residual"] < 0 for row in paired)}
    report = {"status": "GYPJ_HEAT_FNO_ALIGNED_V27_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "by_bank": by_bank,
              "distinct_training_jobs": 21, "bank_seed_model_rows": len(rows),
              "original_backbone_reused_across_banks": True,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"cohort": sha(COHORT_LOCK), "holdout": sha(HOLDOUT),
                                "labels": sha(HOLDOUT_DIR / "labels.npz"),
                                "validation": sha(VALIDATION), "targets": sha(TARGET_SUMMARY),
                                "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def replay(evaluation, output, table):
    if output.exists() or table.exists():
        raise FileExistsError("Heat aligned replay output exists")
    chain(require_validation=True)
    summary_file = evaluation / "summary.json"
    summary = json.loads(summary_file.read_text())
    if (summary["status"] != "GYPJ_HEAT_FNO_ALIGNED_V27_HOLDOUT_EVALUATED_EXPLORATORY" or
            summary["source_hashes"]["cohort"] != sha(COHORT_LOCK) or
            summary["source_hashes"]["holdout"] != sha(HOLDOUT) or
            summary["source_hashes"]["validation"] != sha(VALIDATION) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("Heat aligned evaluation source differs")
    raw, q, z, x, target = context()
    physical = make_system("nonlinear_heat_fem")
    rows = []
    for expected in summary["rows"]:
        bank, mode, seed = expected["bank"], expected["mode"], expected["seed"]
        net, _, file = checkpoint(bank, mode, seed, raw)
        vectors = vector_path(evaluation, bank, mode, seed)
        if expected["checkpoint_sha256"] != sha(file) or expected["vectors_sha256"] != sha(vectors):
            raise ValueError("Heat aligned checkpoint/vector changed")
        with np.load(vectors, allow_pickle=False) as saved:
            prediction, state, residual = (saved[key] for key in
                                           ("prediction_std", "physical_prediction", "residual_per_sample"))
        if prediction.shape != target.shape or state.shape != z.shape or residual.shape != (len(q),):
            raise ValueError("Heat aligned vector shape differs")
        spots = [0, len(q) // 2, len(q) - 1]
        net.double().eval()
        with torch.no_grad():
            fresh = net(torch.as_tensor(x[spots], dtype=torch.float64)).numpy()
        errors = [float(np.max(np.abs(fresh - prediction[spots]))),
                  float(np.max(np.abs(state - (prediction * raw["z_scale"] + raw["z_mean"])))),
                  max(abs(float(np.linalg.norm(physical.residual(state[i], q[i])) /
                                    math.sqrt(physical.state_dimension)) - residual[i]) for i in spots)]
        mse, residual_mean = float(np.mean((prediction - target) ** 2)), float(residual.mean())
        if (max(errors) > 2e-8 or
                abs(mse - expected["standardized_mse"]) > 1e-12 or
                abs(residual_mean - expected["physical_residual_mean"]) > 1e-12):
            raise ValueError(f"Heat aligned holdout replay differs: {bank}/{mode}/{seed}")
        rows.append({"bank": bank, "mode": mode, "seed": seed,
                     "standardized_mse": mse, "physical_residual_mean": residual_mean,
                     "trainable_parameters": expected["trainable_parameters"],
                     "checkpoint_sha256": sha(file), "vectors_sha256": sha(vectors)})
    if len(rows) != 27:
        raise ValueError("Heat aligned bank matrix incomplete")
    fields = tuple(rows[0])
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_GYPJ_HEAT_FNO_ALIGNED_V27_HOLDOUT_REPLAY_EXPLORATORY",
              "bank_seed_model_rows": len(rows), "distinct_training_jobs": 21,
              "holdout_count": len(q),
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"cohort": sha(COHORT_LOCK), "holdout": sha(HOLDOUT),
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
                      ("status", "bank_seed_model_rows", "distinct_training_jobs", "by_bank")
                      if key in result}, indent=2))


if __name__ == "__main__":
    main()
