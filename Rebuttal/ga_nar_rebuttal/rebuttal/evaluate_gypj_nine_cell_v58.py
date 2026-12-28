"""One fresh physical holdout per system for all nine GypJ model families."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.confirm_gypj_three_system_v56 import state_from_prediction
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.train_gypj_missing_backbones_v58 import (
    CONFIG, LOCK as TRAIN_LOCK, RUN as TRAINING, checked, network,
)

LOCK = ROOT / "configs/gypj_nine_cell_eval_locked_v58.json"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_NINE_CELL_HOLDOUT_V58"
EVAL = ROOT / "rebuttal_runs/E06_GYPJ_NINE_CELL_EVAL_V58"
SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
KINDS = ("deeponet", "fno1d", "pinn")
VARIANTS = ("original", "physical", "rank_matched_random")


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def checkpoint(system, kind, variant, seed, raw):
    if [system, kind] in checked()[0]["cells"]:
        folder = TRAINING / system / kind / variant / str(seed)
        file = folder / "checkpoint.pt"
        metrics = json.loads((folder / "metrics.json").read_text())
        if (metrics["status"] != "GYPJ_V58_VALIDATION_SELECTED_CHECKPOINT" or
                metrics["source_hashes"]["lock"] != sha(TRAIN_LOCK) or
                metrics["source_hashes"]["checkpoint"] != sha(file) or
                metrics["test_or_holdout_used_for_selection"]):
            raise ValueError(f"V58 checkpoint differs: {system}/{kind}/{variant}/{seed}")
        net = network(system, kind, variant, seed, raw)
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        return net, file, metrics["trainable_real_parameters"]
    if system == "ieee118_acpf" and kind == "deeponet":
        from rebuttal.verify_gypj_stable_rank4_v25 import checkpoint as load
        projector = system_arrays(system)[4]
        mode = {"original": "original", "physical": "physical_exact4",
                "rank_matched_random": "random_exact4"}[variant]
        net, metrics, file = load(mode, seed, raw, projector)
        return net, file, metrics["trainable_parameters"]
    if system == "nonlinear_heat_fem" and kind == "fno1d":
        from rebuttal.run_gypj_heat_rank3_fno_v42 import checkpoint as load
        net, metrics, file = load(variant, seed, raw)
        return net, file, metrics["trainable_parameters"]
    if system == "kuramoto64" and kind == "deeponet":
        from rebuttal.run_gypj_kuramoto_centered_pi_v53 import checkpoint as load
        net, metrics, file = load(variant, seed, raw)
        return net, file, metrics["trainable_parameters"]
    if system == "ieee118_acpf" and kind == "pinn":
        from rebuttal.verify_gypj_pinn_exact_rank5_v22 import (
            LOCK as pinn_lock, checkpoint as load,
        )
        mode = {"original": "original", "physical": "physical_exact5",
                "rank_matched_random": "random_exact5"}[variant]
        scale = json.loads(pinn_lock.read_text())["config"]["adapter_scale"]
        net, metrics, file = load(mode, seed, system_arrays(system)[4], scale)
        return net, file, metrics["trainable_parameters"]
    raise ValueError(f"unregistered V58 cell: {system}/{kind}")


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg, training_lock = checked()
    if len(training_lock["jobs"]) != 15:
        raise ValueError("V58 training lock incomplete")
    records = []
    for system in SYSTEMS:
        raw, *_ = system_arrays(system)
        for kind in KINDS:
            for seed in cfg["seeds"]:
                for variant in VARIANTS:
                    _, file, count = checkpoint(system, kind, variant, seed, raw)
                    records.append({"system": system, "kind": kind, "variant": variant,
                                    "seed": seed, "parameters": count,
                                    "checkpoint_sha256": sha(file)})
    if len(records) != 81:
        raise ValueError("V58 missing nine-cell models")
    for system in SYSTEMS:
        for kind in KINDS:
            for seed in cfg["seeds"]:
                arms = {r["variant"]: r for r in records if r["system"] == system and
                        r["kind"] == kind and r["seed"] == seed}
                if arms["physical"]["parameters"] != arms["rank_matched_random"]["parameters"]:
                    raise ValueError(f"V58 adapted capacity mismatch: {system}/{kind}/{seed}")
    result = {"status": "LOCKED_GYPJ_NINE_CELL_V58_HOLDOUT_UNGENERATED",
              "records": records, "config": cfg,
              "source_hashes": {"config": sha(CONFIG), "training_lock": sha(TRAIN_LOCK),
                                "evaluator": sha(Path(__file__))},
              "holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(result, indent=2) + "\n")
    return result


def locked():
    cfg, _ = checked()
    result = json.loads(LOCK.read_text())
    if (result["status"] != "LOCKED_GYPJ_NINE_CELL_V58_HOLDOUT_UNGENERATED" or
            len(result["records"]) != 81 or result["config"] != cfg or
            result["source_hashes"]["config"] != sha(CONFIG) or
            result["source_hashes"]["training_lock"] != sha(TRAIN_LOCK) or
            result["source_hashes"]["evaluator"] != sha(Path(__file__))):
        raise ValueError("V58 evaluation lock differs")
    return cfg, result


def generate(system):
    cfg, lock = locked()
    if system not in SYSTEMS:
        raise ValueError(system)
    folder = HOLDOUT / system
    if folder.exists():
        raise FileExistsError(folder)
    rng = np.random.default_rng(cfg["holdout"]["seed_by_system"][system])
    physical = make_system(system)
    n = cfg["holdout"]["count"]
    if system == "ieee118_acpf":
        scale = rng.uniform(.85, 1.15, (n, 1))
        q = scale * (1 + rng.uniform(-.05, .05, (n, 99)))
    elif system == "nonlinear_heat_fem":
        q = rng.uniform(-1, 1, (n, 16))
    else:
        z = rng.uniform(-.3, .3, (n, 63))
        q = np.asarray([physical.parameter_from_state(row) for row in z])
    if system != "kuramoto64":
        with ProcessPoolExecutor(max_workers=8) as pool:
            z = np.concatenate(list(pool.map(_generate_chunk,
                          [(system, chunk) for chunk in np.array_split(q, 8)])))
    residual = np.asarray([np.linalg.norm(physical.residual(state, parameter)) /
                           math.sqrt(physical.state_dimension)
                           for state, parameter in zip(z, q)])
    if (z.shape != (n, physical.state_dimension) or not np.isfinite(z).all() or
            residual.max() > 1e-8):
        raise ValueError("V58 real solver labels invalid")
    raw, *_ = system_arrays(system)
    fresh = row_hashes(q)
    overlap = {part: len(fresh & row_hashes(raw["q"][raw[part].astype(int)]))
               for part in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == q.shape[1]:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError("V58 holdout overlaps prior inputs")
    folder.mkdir(parents=True)
    labels = folder / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    report = {"status": "PASS_GYPJ_V58_REAL_PHYSICAL_LABELS_UNEVALUATED",
              "system": system, "count": n, "max_label_residual": float(residual.max()),
              "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
              "lock_sha256": sha(LOCK), "evaluation_started": False}
    (folder / "quality.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate(system):
    cfg, lock = locked()
    if system not in SYSTEMS:
        raise ValueError(system)
    labels = HOLDOUT / system / "labels.npz"
    quality = json.loads((labels.parent / "quality.json").read_text())
    if (quality["status"] != "PASS_GYPJ_V58_REAL_PHYSICAL_LABELS_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or
            quality["lock_sha256"] != sha(LOCK) or quality["evaluation_started"] or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V58 holdout source differs")
    folder = EVAL / system
    if folder.exists():
        raise FileExistsError(folder)
    with np.load(labels, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
    raw, *_ = system_arrays(system)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = ((z[:, raw["retained_output_indices"].astype(int)] if system == "ieee118_acpf" else z)
         - raw["z_mean"]) / raw["z_scale"]
    physical = make_system(system)
    frozen = {(r["kind"], r["variant"], r["seed"]): r for r in lock["records"]
              if r["system"] == system}
    torch.set_num_threads(4)
    rows = []
    for kind in KINDS:
        for seed in cfg["seeds"]:
            for variant in VARIANTS:
                net, file, count = checkpoint(system, kind, variant, seed, raw)
                if (sha(file) != frozen[(kind, variant, seed)]["checkpoint_sha256"] or
                        count != frozen[(kind, variant, seed)]["parameters"]):
                    raise ValueError(f"V58 frozen checkpoint differs: {system}/{kind}/{variant}/{seed}")
                net.double().eval()
                with torch.no_grad():
                    pred = np.concatenate([net(torch.as_tensor(chunk, dtype=torch.float64)).numpy()
                                           for chunk in np.array_split(x, math.ceil(len(x) / 128))])
                state = state_from_prediction(system, pred, z, raw)
                residual = np.asarray([np.linalg.norm(physical.residual(s, parameter)) /
                                       math.sqrt(physical.state_dimension)
                                       for s, parameter in zip(state, q)])
                vector = folder / kind / variant / str(seed) / "vectors.npz"
                vector.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(vector, prediction_std=pred, state=state,
                                    residual_per_sample=residual)
                rows.append({"system": system, "kind": kind, "variant": variant,
                             "seed": seed, "mse": float(np.mean((pred - y) ** 2)),
                             "residual": float(residual.mean()), "parameters": count,
                             "checkpoint_sha256": sha(file), "vector_sha256": sha(vector)})
    summary = {}
    for kind in KINDS:
        group = {(r["variant"], r["seed"]): r for r in rows if r["kind"] == kind}
        summary[kind] = {
            "means": {variant: {metric: statistics.mean(group[(variant, seed)][metric]
                                                   for seed in cfg["seeds"])
                                for metric in ("mse", "residual")}
                      for variant in VARIANTS},
            "physical_wins": {other: {metric: sum(group[("physical", seed)][metric] <
                                             group[(other, seed)][metric]
                                             for seed in cfg["seeds"])
                                      for metric in ("mse", "residual")}
                              for other in ("original", "rank_matched_random")}}
    result = {"status": "GYPJ_V58_NINE_CELL_SYSTEM_EVALUATED",
              "system": system, "rows": rows, "summary": summary,
              "holdout_count": len(q), "holdout_used_for_selection": False,
              "source_hashes": {"lock": sha(LOCK), "labels": sha(labels),
                                "evaluator": sha(Path(__file__))}}
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "generate", "evaluate"), required=True)
    parser.add_argument("--system", choices=SYSTEMS)
    args = parser.parse_args()
    if args.phase != "prepare" and args.system is None:
        parser.error("system required")
    result = {"prepare": prepare, "generate": generate, "evaluate": evaluate}[args.phase](
        *(() if args.phase == "prepare" else (args.system,)))
    print(json.dumps({k: result[k] for k in ("status", "system", "count", "summary")
                      if k in result}, indent=2))


if __name__ == "__main__":
    main()
