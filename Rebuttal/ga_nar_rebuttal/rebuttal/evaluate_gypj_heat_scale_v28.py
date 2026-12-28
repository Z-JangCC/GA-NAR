"""Evaluate and replay validation-selected frozen Heat FNO adapter scales."""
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
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_heat_scale_v28 import (
    CONFIG, HOLDOUT_LOCK, HOLDOUT_QUALITY, LOCK, SCAN,
)
from rebuttal.verify_gypj_heat_aligned_v27 import BANKS, MODES, SEEDS, checkpoint

LABELS = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_SCALE_HOLDOUT_V28/labels.npz"
STATUS = "GYPJ_HEAT_FNO_SCALE_V28_HOLDOUT_EVALUATED_EXPLORATORY"


def chain():
    lock, holdout, quality, scan = [json.loads(path.read_text()) for path in
                                   (LOCK, HOLDOUT_LOCK, HOLDOUT_QUALITY, SCAN)]
    if (lock["status"] != "LOCKED_GYPJ_HEAT_FNO_SCALE_V28_UNSCANNED" or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            holdout["status"] != "LOCKED_GYPJ_HEAT_SCALE_HOLDOUT_V28_UNEVALUATED" or
            holdout["source_hashes"]["scale_lock"] != sha(LOCK) or
            quality["status"] != "GYPJ_HEAT_SCALE_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT_LOCK) or
            quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values()) or
            scan["status"] != "PASS_GYPJ_HEAT_SCALE_V28_VALIDATION_SELECTED_HOLDOUT_UNREAD" or
            scan["source_hashes"]["scale_lock"] != sha(LOCK) or
            scan["source_hashes"]["holdout_lock"] != sha(HOLDOUT_LOCK) or
            scan["candidate_rows"] != 108 or
            scan["test_or_holdout_used_for_selection"]):
        raise ValueError("Heat V28 validation/holdout chain differs")
    return lock, scan


def context():
    raw, _, _, _, _, dataset, _, _ = system_arrays("nonlinear_heat_fem")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z - raw["z_mean"]) / raw["z_scale"]
    return raw, q, z, x, target


def vector_path(root, bank, mode, seed):
    return (root / "original" / str(seed) / "vectors.npz" if mode == "original"
            else root / str(bank) / mode / str(seed) / "vectors.npz")


def scale_for(scan, bank, mode):
    return 0.0 if mode == "original" else scan["selections"][str(bank)][mode]["selected_scale"]


def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    lock, scan = chain()
    raw, q, z, x, target = context()
    physical = make_system("nonlinear_heat_fem")
    output.mkdir(parents=True)
    original_cache = {}
    rows = []
    for bank in BANKS:
        for seed in SEEDS:
            for mode in MODES:
                if mode == "original" and seed in original_cache:
                    rows.append({**original_cache[seed], "bank": bank})
                    continue
                net, metrics, file = checkpoint(bank, mode, seed, raw)
                key = (f"original/{seed}" if mode == "original"
                       else f"{bank}/{mode}/{seed}")
                if lock["checkpoint_sha256"][key] != sha(file):
                    raise ValueError(f"Heat V28 checkpoint changed: {key}")
                scale = scale_for(scan, bank, mode)
                if mode != "original":
                    net.modulator.adapter_scale = scale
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
                    raise ValueError("Heat V28 nonfinite prediction/residual")
                vectors = vector_path(output, bank, mode, seed)
                vectors.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(vectors, prediction_std=prediction,
                                    physical_prediction=state, residual_per_sample=residual)
                row = {"bank": bank, "mode": mode, "seed": seed,
                       "selected_scale": scale,
                       "standardized_mse": float(np.mean((prediction - target) ** 2)),
                       "physical_residual_mean": float(residual.mean()),
                       "trainable_parameters": metrics["trainable_parameters"],
                       "checkpoint_sha256": sha(file), "vectors_sha256": sha(vectors)}
                rows.append(row)
                if mode == "original":
                    original_cache[seed] = row
    by_bank = {}
    for bank in BANKS:
        summaries = {}
        for mode in MODES:
            group = [row for row in rows if row["bank"] == bank and row["mode"] == mode]
            summaries[mode] = {"selected_scale": group[0]["selected_scale"],
                               "mse_mean": statistics.mean(row["standardized_mse"] for row in group),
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
                             "mse_wins_vs_generic": sum(row["physics_minus_generic_mse"] < 0 for row in paired),
                             "residual_wins_vs_generic": sum(row["physics_minus_generic_residual"] < 0 for row in paired)}
    report = {"status": STATUS, "holdout_count": len(q),
              "bank_seed_model_rows": len(rows), "distinct_training_jobs": 21,
              "original_backbone_reused_across_banks": True,
              "rows": rows, "by_bank": by_bank,
              "all_scales_in_validation_scan": True,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"scale_lock": sha(LOCK), "holdout_lock": sha(HOLDOUT_LOCK),
                                "labels": sha(LABELS), "validation_scan": sha(SCAN),
                                "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def replay(evaluation, output, table):
    if output.exists() or table.exists():
        raise FileExistsError("Heat V28 replay output exists")
    lock, scan = chain()
    summary_file = evaluation / "summary.json"
    summary = json.loads(summary_file.read_text())
    if (summary["status"] != STATUS or
            summary["source_hashes"]["scale_lock"] != sha(LOCK) or
            summary["source_hashes"]["holdout_lock"] != sha(HOLDOUT_LOCK) or
            summary["source_hashes"]["labels"] != sha(LABELS) or
            summary["source_hashes"]["validation_scan"] != sha(SCAN) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("Heat V28 evaluated source differs")
    raw, q, z, x, target = context()
    physical = make_system("nonlinear_heat_fem")
    rows = []
    for expected in summary["rows"]:
        bank, mode, seed = expected["bank"], expected["mode"], expected["seed"]
        net, metrics, file = checkpoint(bank, mode, seed, raw)
        scale = scale_for(scan, bank, mode)
        if mode != "original":
            net.modulator.adapter_scale = scale
        vectors = vector_path(evaluation, bank, mode, seed)
        if (expected["checkpoint_sha256"] != sha(file) or
                expected["vectors_sha256"] != sha(vectors) or
                expected["selected_scale"] != scale):
            raise ValueError("Heat V28 checkpoint/vector/scale changed")
        with np.load(vectors, allow_pickle=False) as saved:
            prediction, state, residual = (saved[key] for key in
                                           ("prediction_std", "physical_prediction", "residual_per_sample"))
        if prediction.shape != target.shape or state.shape != z.shape or residual.shape != (len(q),):
            raise ValueError("Heat V28 vector shape differs")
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
            raise ValueError(f"Heat V28 holdout replay differs: {bank}/{mode}/{seed}")
        rows.append({"bank": bank, "mode": mode, "seed": seed,
                     "selected_scale": scale, "standardized_mse": mse,
                     "physical_residual_mean": residual_mean,
                     "trainable_parameters": expected["trainable_parameters"],
                     "checkpoint_sha256": sha(file), "vectors_sha256": sha(vectors)})
    if len(rows) != 27:
        raise ValueError("Heat V28 bank matrix incomplete")
    fields = tuple(rows[0])
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_GYPJ_HEAT_FNO_SCALE_V28_HOLDOUT_REPLAY_EXPLORATORY",
              "bank_seed_model_rows": len(rows), "distinct_training_jobs": 21,
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"scale_lock": sha(LOCK), "holdout_lock": sha(HOLDOUT_LOCK),
                                "labels": sha(LABELS), "validation_scan": sha(SCAN),
                                "evaluation": sha(summary_file), "table": sha(table),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("evaluate", "replay"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    if args.phase == "evaluate":
        result = evaluate(args.out.resolve())
    else:
        if args.evaluation is None or args.table is None:
            parser.error("--evaluation and --table required")
        result = replay(args.evaluation.resolve(), args.out.resolve(), args.table.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "bank_seed_model_rows", "by_bank") if key in result}, indent=2))


if __name__ == "__main__":
    main()
