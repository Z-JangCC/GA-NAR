"""Symmetric validation-only scale test for frozen rank-10 exact-trace adapters."""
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
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.verify_e06_ieee_exact_rank10_v21 import MODES, checkpoint

CONFIG = ROOT / "configs/gypj_e06_ieee_rank10_exact_scale_v32.json"
HOLDOUT_CONFIG = ROOT / "configs/gypj_e06_ieee_rank10_exact_scale_holdout_v32.json"
LOCK = ROOT / "configs/gypj_e06_ieee_rank10_exact_scale_locked_v32.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_rank10_exact_scale_holdout_locked_v32.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_RANK10_EXACT_SCALE_HOLDOUT_V32/labels.npz"
SCAN = ROOT / "audits/gypj_ieee_rank10_exact_scale_v32_validation_scan.json"
V21_SUMMARY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_EXACT_RANK10_EVAL_V21/summary.json"
V21_REPLAY = ROOT / "audits/gypj_e06_ieee_exact_rank10_v21_holdout_verification.json"
V21_VALIDATION = ROOT / "audits/gypj_e06_ieee_exact_rank10_v21_validation.json"
STATUS = "LOCKED_GYPJ_IEEE_RANK10_EXACT_SCALE_V32_UNSCANNED"
HOLDOUT_STATUS = "LOCKED_GYPJ_IEEE_RANK10_EXACT_SCALE_HOLDOUT_V32_UNEVALUATED"
RESULT_STATUS = "GYPJ_IEEE_RANK10_EXACT_SCALE_V32_HOLDOUT_EVALUATED_EXPLORATORY"


def configure_generator():
    generator.CONFIG = HOLDOUT_CONFIG
    generator.TRAIN_LOCK = LOCK
    generator.PRIOR = sorted({*generator.PRIOR, *(
        path for path in (ROOT / "rebuttal_runs").glob("**/labels.npz")
        if _ieee_labels(path))})


def _ieee_labels(path):
    with np.load(path, allow_pickle=False) as saved:
        return "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 99


def prepare():
    if LOCK.exists() or HOLDOUT.exists() or LABELS.parent.exists():
        raise FileExistsError("V32 lock or holdout already exists")
    cfg, previous, replay, validation = [json.loads(path.read_text()) for path in
                                         (CONFIG, V21_SUMMARY, V21_REPLAY, V21_VALIDATION)]
    if (cfg["status"] != "PRESPECIFIED_POST_V21_EQUAL_GRID_RANK10_EXACT_SCALE_TEST" or
            cfg["adapter_scales"] != [0.0, .001, .003, .005, .01, .02, .03, .05] or
            cfg["holdout_used_for_selection"] or cfg["training_or_checkpoint_reselection"] or
            previous["status"] != "GYPJ_IEEE_EXACT_RANK10_V21_HOLDOUT_EVALUATED_DIAGNOSTIC" or
            replay["status"] != "PASS_GYPJ_IEEE_EXACT_RANK10_V21_HOLDOUT_REPLAY_DIAGNOSTIC" or
            replay["source_hashes"]["evaluation"] != sha(V21_SUMMARY) or
            validation["status"] != "PASS_GYPJ_IEEE_EXACT_RANK10_V21_VALIDATION_HOLDOUT_UNREAD"):
        raise ValueError("V32 frozen model or protocol differs")
    raw, _, _, _, projector, dataset, _, _ = system_arrays("ieee118_acpf")
    jobs = []
    for seed in cfg["seeds"]:
        for mode in MODES:
            net, metrics, file = checkpoint(mode, seed, raw, projector)
            jobs.append({"seed": seed, "mode": mode,
                         "checkpoint_sha256": sha(file),
                         "trainable_parameters": metrics["trainable_parameters"]})
    lock = {"status": STATUS, "config": cfg, "jobs": jobs,
            "source_hashes": {"config": sha(CONFIG), "v21_summary": sha(V21_SUMMARY),
                              "v21_replay": sha(V21_REPLAY),
                              "v21_validation": sha(V21_VALIDATION),
                              "dataset": sha(dataset), "code": sha(Path(__file__))},
            "test_or_holdout_used_for_selection": False,
            "submitted_appendix_j_certified": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    configure_generator()
    holdout = generator.prepare(HOLDOUT)
    holdout["status"] = HOLDOUT_STATUS
    holdout["wrapper_sha256"] = sha(Path(__file__))
    HOLDOUT.write_text(json.dumps(holdout, indent=2) + "\n")
    return lock


def generate():
    configure_generator()
    holdout = json.loads(HOLDOUT.read_text())
    if (holdout["status"] != HOLDOUT_STATUS or
            holdout["wrapper_sha256"] != sha(Path(__file__)) or
            holdout["source_hashes"]["training_lock"] != sha(LOCK)):
        raise ValueError("V32 holdout lock differs")
    return generator.generate(HOLDOUT, LABELS.parent)


def chain(require_scan=False):
    lock, holdout, quality = [json.loads(path.read_text()) for path in
                              (LOCK, HOLDOUT, LABELS.with_name("label_quality.json"))]
    if (lock["status"] != STATUS or lock["source_hashes"]["code"] != sha(Path(__file__)) or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            holdout["status"] != HOLDOUT_STATUS or
            holdout["source_hashes"]["training_lock"] != sha(LOCK) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values()) or
            lock["test_or_holdout_used_for_selection"]):
        raise ValueError("V32 source/holdout chain differs")
    scan = None
    if require_scan:
        scan = json.loads(SCAN.read_text())
        if (scan["status"] != "PASS_GYPJ_IEEE_RANK10_EXACT_SCALE_V32_VALIDATION_HOLDOUT_UNREAD" or
                scan["source_hashes"]["lock"] != sha(LOCK) or
                scan["source_hashes"]["holdout"] != sha(HOLDOUT) or
                scan["candidate_rows"] != 48 or
                scan["test_or_holdout_used_for_selection"]):
            raise ValueError("V32 validation-first selection differs")
    return lock, scan


def validation_scan():
    if SCAN.exists():
        raise FileExistsError(SCAN)
    lock, _ = chain()
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    val = raw["val"].astype(int)
    x = torch.as_tensor(((raw["q"][val] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32))
    y = torch.as_tensor(((raw["z"][val] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32))
    rows = []
    for seed in (0, 1, 2):
        for mode in ("physical_exact10", "random_exact10"):
            net, _, file = checkpoint(mode, seed, raw, projector)
            job, = (row for row in lock["jobs"] if row["seed"] == seed and row["mode"] == mode)
            if job["checkpoint_sha256"] != sha(file):
                raise ValueError("V32 checkpoint changed")
            net.float().eval()
            for scale in lock["config"]["adapter_scales"]:
                net.modulator.adapter_scale = scale
                with torch.no_grad():
                    mse = float(np.mean([((net(x[i:i+256]) - y[i:i+256]).square().mean().item())
                                         for i in range(0, len(x), 256)]))
                rows.append({"seed": seed, "mode": mode, "scale": scale,
                             "validation_mse": mse})
    selected = {}
    for mode in ("physical_exact10", "random_exact10"):
        candidates = [{"scale": scale,
                       "mean_validation_mse": statistics.mean(
                           row["validation_mse"] for row in rows
                           if row["mode"] == mode and row["scale"] == scale)}
                      for scale in lock["config"]["adapter_scales"]]
        chosen = min(candidates, key=lambda row: (row["mean_validation_mse"], row["scale"]))
        selected[mode] = {"selected_scale": chosen["scale"], "candidates": candidates}
    report = {"status": "PASS_GYPJ_IEEE_RANK10_EXACT_SCALE_V32_VALIDATION_HOLDOUT_UNREAD",
              "candidate_rows": len(rows), "rows": rows, "selected": selected,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "holdout": sha(HOLDOUT),
                                "quality": sha(LABELS.with_name("label_quality.json")),
                                "code": sha(Path(__file__))}}
    SCAN.parent.mkdir(parents=True, exist_ok=True)
    SCAN.write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    lock, scan = chain(require_scan=True)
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
            net, metrics, file = checkpoint(mode, seed, raw, projector)
            job, = (row for row in lock["jobs"] if row["seed"] == seed and row["mode"] == mode)
            if job["checkpoint_sha256"] != sha(file):
                raise ValueError("V32 checkpoint source changed")
            scale = 0.0 if mode == "original" else scan["selected"][mode]["selected_scale"]
            if mode != "original":
                net.modulator.adapter_scale = scale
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
            rows.append({"mode": mode, "seed": seed, "selected_scale": scale,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "checkpoint_sha256": sha(file), "vectors_sha256": sha(vectors)})
    summaries = {}
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        summaries[mode] = {"selected_scale": group[0]["selected_scale"],
                           "mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                           "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
                           "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                           "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                           "trainable_parameters": group[0]["trainable_parameters"]}
    paired = []
    for seed in (0, 1, 2):
        group = {row["mode"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed,
                       "physical_minus_original_mse": group["physical_exact10"]["standardized_mse"] - group["original"]["standardized_mse"],
                       "physical_minus_random_mse": group["physical_exact10"]["standardized_mse"] - group["random_exact10"]["standardized_mse"],
                       "physical_minus_random_residual": group["physical_exact10"]["physical_residual_mean"] - group["random_exact10"]["physical_residual_mean"]})
    report = {"status": RESULT_STATUS, "holdout_count": len(q),
              "rows": rows, "summaries": summaries, "paired": paired,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "holdout": sha(HOLDOUT),
                                "labels": sha(LABELS), "scan": sha(SCAN),
                                "evaluator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def replay(evaluation, output, table):
    if output.exists() or table.exists():
        raise FileExistsError("V32 replay output exists")
    lock, scan = chain(require_scan=True)
    summary_file = evaluation / "summary.json"
    summary = json.loads(summary_file.read_text())
    if (summary["status"] != RESULT_STATUS or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            summary["source_hashes"]["holdout"] != sha(HOLDOUT) or
            summary["source_hashes"]["labels"] != sha(LABELS) or
            summary["source_hashes"]["scan"] != sha(SCAN)):
        raise ValueError("V32 evaluated source differs")
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    rows = []
    for expected in summary["rows"]:
        mode, seed = expected["mode"], expected["seed"]
        net, _, file = checkpoint(mode, seed, raw, projector)
        scale = 0.0 if mode == "original" else scan["selected"][mode]["selected_scale"]
        if mode != "original":
            net.modulator.adapter_scale = scale
        vectors = evaluation / mode / str(seed) / "vectors.npz"
        if (expected["checkpoint_sha256"] != sha(file) or
                expected["vectors_sha256"] != sha(vectors) or
                expected["selected_scale"] != scale):
            raise ValueError("V32 checkpoint/vector/scale changed")
        with np.load(vectors, allow_pickle=False) as saved:
            prediction, state, residual = (saved[key] for key in
                                           ("prediction_std", "physical_prediction", "residual_per_sample"))
        if prediction.shape != target.shape or state.shape != z.shape or residual.shape != (len(q),):
            raise ValueError("V32 vector shape differs")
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
            raise ValueError(f"V32 holdout replay differs: {mode}/{seed}")
        rows.append({"mode": mode, "seed": seed, "selected_scale": scale,
                     "standardized_mse": mse, "physical_residual_mean": residual_mean,
                     "trainable_parameters": expected["trainable_parameters"],
                     "checkpoint_sha256": sha(file), "vectors_sha256": sha(vectors)})
    if len(rows) != 9:
        raise ValueError("V32 matrix incomplete")
    fields = tuple(rows[0])
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_GYPJ_IEEE_RANK10_EXACT_SCALE_V32_HOLDOUT_REPLAY",
              "jobs": len(rows), "holdout_count": len(q),
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "holdout": sha(HOLDOUT),
                                "labels": sha(LABELS), "scan": sha(SCAN),
                                "evaluation": sha(summary_file), "table": sha(table),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "generate", "scan", "evaluate", "replay"), required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--evaluation", type=Path)
    parser.add_argument("--table", type=Path)
    args = parser.parse_args()
    if args.phase == "prepare":
        result = prepare()
    elif args.phase == "generate":
        result = generate()
    elif args.phase == "scan":
        result = validation_scan()
    elif args.phase == "evaluate":
        if args.out is None:
            parser.error("--out required")
        result = evaluate(args.out.resolve())
    else:
        if args.evaluation is None or args.out is None or args.table is None:
            parser.error("--evaluation, --out, --table required")
        result = replay(args.evaluation.resolve(), args.out.resolve(), args.table.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "candidate_rows", "selected", "summaries", "paired") if key in result}, indent=2))


if __name__ == "__main__":
    main()
