"""Fresh solver holdouts for frozen Heat DeepONet and Kuramoto FNO-2D."""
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
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.train_gypj_v59 import CONFIG, LOCK as TRAIN_LOCK, RUN as TRAINING, checked, heat_original, model

LOCK = ROOT / "configs/gypj_heat_deeponet_kuramoto_fno2d_eval_locked_v59.json"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_DEEPONET_KURAMOTO_FNO2D_HOLDOUT_V59"
EVAL = ROOT / "rebuttal_runs/E06_GYPJ_HEAT_DEEPONET_KURAMOTO_FNO2D_EVAL_V59"
SYSTEMS = ("nonlinear_heat_fem", "kuramoto64")
VARIANTS = ("original", "physical", "rank_matched_random")


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest()
            for row in rows}


def checkpoint(system, variant, seed):
    if system == "nonlinear_heat_fem" and variant == "original":
        net, file = heat_original(seed)
        return net, file, sum(p.numel() for p in net.parameters() if p.requires_grad)
    folder = TRAINING / system / variant / str(seed)
    file = folder / "checkpoint.pt"
    metrics = json.loads((folder / "metrics.json").read_text())
    if (metrics["status"] != "GYPJ_V59_FROZEN_TRAINING" or
            metrics["source_hashes"]["lock"] != sha(TRAIN_LOCK) or
            metrics["source_hashes"]["checkpoint"] != sha(file) or
            metrics["test_or_holdout_used_for_selection"]):
        raise ValueError(f"V59 checkpoint differs: {system}/{variant}/{seed}")
    net = model(system, variant, seed)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    return net, file, metrics["trainable_real_parameters"]


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg, _ = checked()
    records = []
    for system in SYSTEMS:
        for seed in cfg["seeds"]:
            counts = {}
            for variant in VARIANTS:
                _, file, count = checkpoint(system, variant, seed)
                counts[variant] = count
                records.append({"system": system, "variant": variant, "seed": seed,
                                "checkpoint_sha256": sha(file), "parameters": count})
            if counts["physical"] != counts["rank_matched_random"]:
                raise ValueError(f"V59 unequal adapter capacity: {system}/{seed}")
    if len(records) != 18:
        raise ValueError("V59 incomplete model matrix")
    result = {"status": "LOCKED_GYPJ_V59_ALL_MODELS_FROZEN_HOLDOUT_UNGENERATED",
              "config": cfg, "records": records,
              "source_hashes": {"config": sha(CONFIG), "training_lock": sha(TRAIN_LOCK),
                                "evaluator": sha(Path(__file__))},
              "holdout_used_for_selection": False}
    LOCK.write_text(json.dumps(result, indent=2) + "\n")
    return result


def locked():
    cfg, _ = checked()
    record = json.loads(LOCK.read_text())
    if (record["status"] != "LOCKED_GYPJ_V59_ALL_MODELS_FROZEN_HOLDOUT_UNGENERATED" or
            len(record["records"]) != 18 or record["config"] != cfg or
            record["source_hashes"]["config"] != sha(CONFIG) or
            record["source_hashes"]["training_lock"] != sha(TRAIN_LOCK) or
            record["source_hashes"]["evaluator"] != sha(Path(__file__))):
        raise ValueError("V59 holdout lock differs")
    return cfg, record


def generate(system):
    cfg, _ = locked()
    if system not in SYSTEMS:
        raise ValueError(system)
    folder = HOLDOUT / system
    if folder.exists():
        raise FileExistsError(folder)
    n = cfg["holdout"]["count"]
    rng = np.random.default_rng(cfg["holdout"]["heat_seed" if system == "nonlinear_heat_fem" else "kuramoto_seed"])
    physical = make_system(system)
    if system == "kuramoto64":
        z = rng.uniform(-.3, .3, (n, 63))
        q = np.asarray([physical.parameter_from_state(state) for state in z])
    else:
        q = rng.uniform(-1, 1, (n, 16))
        with ProcessPoolExecutor(max_workers=8) as pool:
            z = np.concatenate(list(pool.map(_generate_chunk,
                          [(system, part) for part in np.array_split(q, 8)])))
    residual = np.asarray([np.linalg.norm(physical.residual(s, parameter)) /
                           math.sqrt(physical.state_dimension)
                           for s, parameter in zip(z, q)])
    if (z.shape != (n, physical.state_dimension) or not np.isfinite(q).all() or
            not np.isfinite(z).all() or residual.max() > 1e-8):
        raise ValueError("V59 physical labels invalid")
    raw, *_ = system_arrays(system)
    fresh = row_hashes(q)
    overlap = {part: len(fresh & row_hashes(raw["q"][raw[part].astype(int)]))
               for part in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == q.shape[1]:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError("V59 input overlap")
    folder.mkdir(parents=True)
    labels = folder / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    quality = {"status": "PASS_GYPJ_V59_REAL_PHYSICAL_LABELS_UNEVALUATED",
               "system": system, "count": n, "max_label_residual": float(residual.max()),
               "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
               "lock_sha256": sha(LOCK), "evaluation_started": False}
    (folder / "quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return quality


def evaluate(system):
    cfg, lock = locked()
    folder = EVAL / system
    if folder.exists():
        raise FileExistsError(folder)
    labels = HOLDOUT / system / "labels.npz"
    quality = json.loads((labels.parent / "quality.json").read_text())
    if (quality["status"] != "PASS_GYPJ_V59_REAL_PHYSICAL_LABELS_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or quality["lock_sha256"] != sha(LOCK) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V59 physical holdout source differs")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    raw, *_ = system_arrays(system)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system(system)
    frozen = {(r["variant"], r["seed"]): r for r in lock["records"] if r["system"] == system}
    torch.set_num_threads(4)
    rows = []
    for seed in cfg["seeds"]:
        for variant in VARIANTS:
            net, file, count = checkpoint(system, variant, seed)
            if (sha(file) != frozen[(variant, seed)]["checkpoint_sha256"] or
                    count != frozen[(variant, seed)]["parameters"]):
                raise ValueError("V59 model changed after holdout lock")
            net.double().eval()
            with torch.no_grad():
                pred = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                       for part in np.array_split(x, math.ceil(len(x) / 128))])
            state = pred * raw["z_scale"] + raw["z_mean"]
            residual = np.asarray([np.linalg.norm(physics.residual(s, parameter)) /
                                   math.sqrt(physics.state_dimension)
                                   for s, parameter in zip(state, q)])
            vector = folder / variant / str(seed) / "vectors.npz"
            vector.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(vector, prediction_std=pred, state=state,
                                residual_per_sample=residual)
            rows.append({"system": system, "variant": variant, "seed": seed,
                         "mse": float(np.mean((pred - y) ** 2)),
                         "residual": float(residual.mean()),
                         "parameters": count, "checkpoint_sha256": sha(file),
                         "vector_sha256": sha(vector)})
    group = {(r["variant"], r["seed"]): r for r in rows}
    means = {variant: {metric: statistics.mean(group[(variant, seed)][metric]
                                                 for seed in cfg["seeds"])
                       for metric in ("mse", "residual")}
             for variant in VARIANTS}
    wins = {other: {metric: sum(group[("physical", seed)][metric] <
                                group[(other, seed)][metric] for seed in cfg["seeds"])
                    for metric in ("mse", "residual")}
            for other in ("original", "rank_matched_random")}
    result = {"status": "GYPJ_V59_ALL_ARMS_EVALUATED", "system": system,
              "rows": rows, "means": means, "physical_wins": wins,
              "holdout_count": len(q), "holdout_used_for_selection": False,
              "submitted_final_method_certified": False,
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
    result = {"prepare": prepare, "generate": generate,
              "evaluate": evaluate}[args.phase](*(() if args.phase == "prepare" else (args.system,)))
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "count", "means", "physical_wins")
                      if key in result}, indent=2))


if __name__ == "__main__":
    main()
