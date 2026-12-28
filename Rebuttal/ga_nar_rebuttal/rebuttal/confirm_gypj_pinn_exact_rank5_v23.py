"""Second disjoint solver holdout for frozen revised exact-rank5 PINNs."""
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
from rebuttal import generate_e06_ieee_lowlabel_holdout as generator
from rebuttal.generate_gypj_pinn_exact_rank5_holdout_v22 import PRIOR as OLD_PRIOR
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.verify_gypj_pinn_exact_rank5_v22 import MODES, checkpoint

CONFIG = ROOT / "configs/gypj_e06_pinn_exact_rank5_confirm_v23.json"
TRAIN_LOCK = ROOT / "configs/gypj_e06_pinn_exact_rank5_training_locked_v22.json"
PRIOR = list(OLD_PRIOR) + [ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_HOLDOUT_V22/labels.npz"]
HOLDOUT = ROOT / "configs/gypj_e06_pinn_exact_rank5_confirm_locked_v23.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_CONFIRM_HOLDOUT_V23/labels.npz"
V22 = ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_EVAL_V22/summary.json"
V22_REPLAY = ROOT / "audits/gypj_e06_pinn_exact_rank5_v22_holdout_verification.json"
STATUS = "LOCKED_GYPJ_PINN_EXACT_RANK5_CONFIRM_V23_UNEVALUATED"


def configure():
    generator.CONFIG, generator.TRAIN_LOCK, generator.PRIOR = CONFIG, TRAIN_LOCK, PRIOR


def prepare():
    prior = json.loads(V22.read_text())
    replay = json.loads(V22_REPLAY.read_text())
    if (prior["status"] != "GYPJ_PINN_EXACT_RANK5_V22_HOLDOUT_EVALUATED_EXPLORATORY" or
            replay["status"] != "PASS_GYPJ_PINN_EXACT_RANK5_V22_HOLDOUT_REPLAY_EXPLORATORY" or
            replay["source_hashes"]["evaluation"] != sha(V22)):
        raise ValueError("V23 requires verified frozen V22 PINN outcome")
    configure()
    result = generator.prepare(HOLDOUT)
    result["status"] = STATUS
    result["v22_summary_sha256"] = sha(V22)
    result["v22_replay_sha256"] = sha(V22_REPLAY)
    result["wrapper_sha256"] = sha(Path(__file__))
    HOLDOUT.write_text(json.dumps(result, indent=2) + "\n")
    return result


def check():
    config, lock, quality = [json.loads(path.read_text()) for path in
                             (CONFIG, HOLDOUT, LABELS.with_name("label_quality.json"))]
    if (config["status"] != "LOCKED_AFTER_V22_OUTCOME_BEFORE_PINN_CONFIRMATION" or
            config["model_evaluation_started"] or config["test_or_holdout_used_for_selection"] or
            lock["status"] != STATUS or lock["wrapper_sha256"] != sha(Path(__file__)) or
            lock["v22_summary_sha256"] != sha(V22) or
            lock["v22_replay_sha256"] != sha(V22_REPLAY) or
            lock["source_hashes"]["training_lock"] != sha(TRAIN_LOCK) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V23 PINN confirmation source differs")


def generate():
    configure()
    lock = json.loads(HOLDOUT.read_text())
    if lock["status"] != STATUS or lock["wrapper_sha256"] != sha(Path(__file__)):
        raise ValueError("V23 PINN confirmation lock differs")
    return generator.generate(HOLDOUT, LABELS.parent)


def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    check()
    lock = json.loads(TRAIN_LOCK.read_text())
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
    report = {"status": "GYPJ_PINN_EXACT_RANK5_V23_FROZEN_CONFIRMATION_EVALUATED",
              "rows": rows, "summaries": summaries, "paired": paired,
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(HOLDOUT), "labels": sha(LABELS),
                                "training_lock": sha(TRAIN_LOCK), "v22": sha(V22),
                                "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def replay(evaluation, output, table):
    if output.exists() or table.exists():
        raise FileExistsError("V23 PINN replay output exists")
    check()
    summary_file = evaluation / "summary.json"
    summary = json.loads(summary_file.read_text())
    if (summary["status"] != "GYPJ_PINN_EXACT_RANK5_V23_FROZEN_CONFIRMATION_EVALUATED" or
            summary["source_hashes"]["lock"] != sha(HOLDOUT) or
            summary["source_hashes"]["labels"] != sha(LABELS) or
            summary["source_hashes"]["v22"] != sha(V22)):
        raise ValueError("V23 PINN evaluation source differs")
    lock = json.loads(TRAIN_LOCK.read_text())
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
                raise ValueError("V23 PINN frozen checkpoint/vector changed")
            with np.load(vectors, allow_pickle=False) as saved:
                prediction, state, residual = (saved[key] for key in
                                               ("prediction_std", "physical_prediction", "residual_per_sample"))
            if prediction.shape != target.shape or state.shape != z.shape or residual.shape != (len(q),):
                raise ValueError("V23 PINN vector shape differs")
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
                raise ValueError(f"V23 PINN holdout replay differs: {mode}/{seed}")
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
    report = {"status": "PASS_GYPJ_PINN_EXACT_RANK5_V23_FROZEN_HOLDOUT_REPLAY",
              "jobs": len(rows), "holdout_count": len(q),
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(HOLDOUT), "labels": sha(LABELS),
                                "v22": sha(V22), "evaluation": sha(summary_file),
                                "table": sha(table), "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "generate", "evaluate", "replay"), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        result = prepare()
    elif args.phase == "generate":
        result = generate()
    elif args.phase == "evaluate":
        if args.out is None:
            parser.error("--out required")
        result = evaluate(args.out.resolve())
    else:
        if args.evaluation is None or args.out is None or args.table is None:
            parser.error("--evaluation, --out, --table required")
        result = replay(args.evaluation.resolve(), args.out.resolve(), args.table.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "jobs", "count", "summaries", "paired") if key in result}, indent=2))


if __name__ == "__main__":
    main()
