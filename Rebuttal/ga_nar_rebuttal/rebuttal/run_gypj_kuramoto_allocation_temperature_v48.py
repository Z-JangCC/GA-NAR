"""Matched training-time allocation calibration on frozen rank-1 DeepONets."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal import run_gypj_kuramoto_rank1_deeponet_v43 as prior

CONFIG = ROOT / "configs/gypj_kuramoto_allocation_temperature_v48.json"
LOCK = ROOT / "configs/gypj_kuramoto_allocation_temperature_locked_v48.json"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_ALLOC_TEMPERATURE_V48"
SELECTION = ROOT / "audits/gypj_kuramoto_alloc_temperature_v48_validation_selection.json"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_ALLOC_TEMPERATURE_HOLDOUT_V48"
EVALUATION = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_ALLOC_TEMPERATURE_EVAL_V48"
ARMS = ("physical", "rank_matched_random", "physical_projector_constant_pi")
SYSTEM = "kuramoto64"


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest() for row in rows}


def grid(arm, cfg):
    return (cfg["constant_pi_grid"] if arm == "physical_projector_constant_pi"
            else cfg["temperature_grid_physical_and_random"])


def reused_index(arm, cfg):
    return cfg["reused_v43_candidates"][arm]


def prior_variant(arm):
    return "physical_projector_uniform_pi" if arm == "physical_projector_constant_pi" else arm


def targets(arm, index, seed, cfg):
    prior_mode = prior_variant(arm)
    ids, centers, rho, pi, projector = prior.variant_arrays(prior_mode, seed)
    parameter = grid(arm, cfg)[index]
    if arm == "physical_projector_constant_pi":
        pi = np.tile([parameter, 1 - parameter], (len(ids), 1))
    else:
        scaled = np.power(np.clip(pi, 1e-12, 1.), parameter)
        pi = scaled / scaled.sum(axis=1, keepdims=True)
    if not np.isfinite(pi).all() or not np.allclose(pi.sum(axis=-1), 1, atol=1e-10):
        raise ValueError("invalid temperature allocation target")
    return ids, centers, rho, pi, projector


def model(arm, seed, raw):
    return prior.model(prior_variant(arm), seed, raw)[0]


def artifact(arm, index, seed, cfg):
    if index == reused_index(arm, cfg):
        source_mode = prior_variant(arm)
        return prior.TRAINING / source_mode / str(seed)
    return TRAINING / arm / str(index) / str(seed)


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = json.loads(CONFIG.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays(SYSTEM)
    v43_lock_path = ROOT / cfg["source_v43_lock"]
    v43_replay_path = ROOT / cfg["source_v43_replay"]
    v47_replay_path = ROOT / cfg["source_v47_replay"]
    v43_lock, v43_replay, v47_replay = (json.loads(path.read_text()) for path in
                                      (v43_lock_path, v43_replay_path, v47_replay_path))
    source_targets = ROOT / cfg["source_targets"]
    if (cfg["status"] != "LOCKED_GYPJ_KURAMOTO_ALLOCATION_TEMPERATURE_V48_BEFORE_TRAINING" or
            cfg["arms"] != list(ARMS) or cfg["seeds"] != [0, 1, 2] or
            cfg["temperature_grid_physical_and_random"] != [.35, .65, 1.] or
            cfg["constant_pi_grid"] != [.5, .7, .9] or
            cfg["reused_v43_candidates"] != {"physical": 2, "rank_matched_random": 2,
                                               "physical_projector_constant_pi": 0} or
            cfg["training"] != {key: json.loads(prior.CONFIG.read_text())[key] for key in cfg["training"]} or
            cfg["test_or_holdout_used_for_selection"] or not cfg["all_candidates_and_seeds_must_be_reported"] or
            cfg["submitted_appendix_j_certified"] or
            v43_lock["status"] != "LOCKED_GYPJ_KURAMOTO_RANK1_DEEPONET_V43" or
            v43_replay["status"] != "PASS_GYPJ_KURAMOTO_RANK1_V43_INDEPENDENT_REPLAY" or
            v47_replay["status"] != "PASS_GYPJ_KURAMOTO_PI_V47_VALIDATION_AND_HOLDOUT_REPLAY" or
            v43_lock["source_hashes"]["targets"] != sha(source_targets) or
            v43_lock["source_hashes"]["dataset"] != sha(dataset)):
        raise ValueError("V48 prior source or symmetric protocol differs")
    records = []
    for seed in cfg["seeds"]:
        initial = [model(arm, seed, raw) for arm in ARMS]
        if (len({state_sha(net.backbone.state_dict()) for net in initial}) != 1 or
                not all(torch.equal(a, b) for left, right in zip(initial, initial[1:])
                        for a, b in zip(left.modulator.parameters(), right.modulator.parameters())) or
                len({sum(p.numel() for p in net.modulator.parameters()) for net in initial}) != 1):
            raise ValueError("V48 initial backbone, adapter weights or capacity differ")
        for arm in ARMS:
            index = reused_index(arm, cfg)
            folder = artifact(arm, index, seed, cfg)
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint_file = folder / "checkpoint.pt"
            if (metrics["checkpoint_sha256"] != sha(checkpoint_file) or
                    metrics["manifest_sha256"] != sha(v43_lock_path)):
                raise ValueError("V48 reused V43 checkpoint differs")
            records.append({"arm": arm, "index": index, "seed": seed,
                            "checkpoint_sha256": sha(checkpoint_file),
                            "best_validation_mse": metrics["best_validation_mse"]})
    report = {"status": "LOCKED_GYPJ_KURAMOTO_ALLOC_TEMPERATURE_V48",
              "config": cfg, "reused_v43_checkpoints": records,
              "source_hashes": {"config": sha(CONFIG), "v43_config": sha(prior.CONFIG),
                                "v43_lock": sha(v43_lock_path), "v43_replay": sha(v43_replay_path),
                                "v47_replay": sha(v47_replay_path),
                                "targets": sha(source_targets), "dataset": sha(dataset),
                                "runner": sha(Path(__file__)),
                                "model_wrapper": sha(ROOT / "rebuttal/operator_backbone_ganar_kuramoto.py")},
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def train(arm, index, seed, device):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
    lock = json.loads(LOCK.read_text()); cfg = lock["config"]
    if (lock["status"] != "LOCKED_GYPJ_KURAMOTO_ALLOC_TEMPERATURE_V48" or
            arm not in ARMS or seed not in cfg["seeds"] or
            index not in range(len(grid(arm, cfg))) or index == reused_index(arm, cfg) or
            any(lock["source_hashes"][key] != sha(path) for key, path in
                (("config", CONFIG), ("v43_lock", ROOT / cfg["source_v43_lock"]),
                 ("targets", ROOT / cfg["source_targets"]), ("runner", Path(__file__)),
                 ("model_wrapper", ROOT / "rebuttal/operator_backbone_ganar_kuramoto.py")))):
        raise ValueError("V48 job or source lock differs")
    folder = artifact(arm, index, seed, cfg)
    if folder.exists():
        raise FileExistsError(folder)
    raw, _, _, _, _, dataset, _, _ = system_arrays(SYSTEM)
    if lock["source_hashes"]["dataset"] != sha(dataset):
        raise ValueError("V48 dataset differs")
    ids, centers, rho, pi, _ = targets(arm, index, seed, cfg)
    net = model(arm, seed, raw)
    torch.manual_seed(2026111170 + seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    net = net.to(device).float()
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    val = raw["val"].astype(int)
    xv = torch.as_tensor(x[val], device=device)
    yv = torch.as_tensor(y[val], device=device)
    xc = torch.as_tensor(((centers - raw["q_mean"]) / raw["q_scale"]).astype(np.float32), device=device)
    rho_t = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_t = torch.as_tensor(pi, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(net.modulator.parameters(), lr=cfg["training"]["learning_rate"],
                                  weight_decay=cfg["training"]["weight_decay"])

    def val_mse():
        net.eval()
        with torch.no_grad():
            return float(np.mean([((net(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                  for i in range(0, len(xv), 256)]))

    best, best_epoch = val_mse(), -1
    best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
    started = time.perf_counter()
    completed = 0
    budget = cfg["training"]
    for epoch in range(budget["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(raw["train"]))
        geometry_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(centers))
        net.train()
        for step, begin in enumerate(range(0, len(raw["train"]), budget["batch_size"])):
            train_ids = raw["train"][order[begin:begin+budget["batch_size"]]].astype(int)
            geo_ids = geometry_order[(np.arange(budget["geometry_batch_size"]) +
                                      step * budget["geometry_batch_size"]) % len(centers)]
            optimizer.zero_grad(set_to_none=True)
            pred = net(torch.as_tensor(x[train_ids], device=device))
            _, aux = net(xc[geo_ids], return_aux=True)
            loss = ((pred - torch.as_tensor(y[train_ids], device=device)).square().mean()
                    + budget["lambda_rho"] * (aux["rho"] - rho_t[geo_ids]).square().mean()
                    + budget["lambda_pi"] * .5 * (aux["pi"].clamp_min(0).sqrt() -
                      pi_t[geo_ids].clamp_min(0).sqrt()).square().sum(dim=-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("V48 nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.modulator.parameters(), 1.0)
            optimizer.step()
        completed = epoch + 1
        score = val_mse()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
        elif epoch - best_epoch >= budget["patience"]:
            break
    folder.mkdir(parents=True)
    checkpoint_file = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "arm": arm, "index": index, "seed": seed,
                "status": "LOCKED_GYPJ_KURAMOTO_ALLOC_TEMPERATURE_V48"}, checkpoint_file)
    metrics = {"status": "LOCKED_GYPJ_KURAMOTO_ALLOC_TEMPERATURE_V48",
               "arm": arm, "index": index, "seed": seed,
               "candidate_value": grid(arm, cfg)[index],
               "best_validation_mse": best, "best_epoch": best_epoch,
               "epochs_completed": completed, "training_wall_sec": time.perf_counter() - started,
               "trainable_parameters": sum(p.numel() for p in net.modulator.parameters()),
               "total_parameters": sum(p.numel() for p in net.parameters()),
               "manifest_sha256": sha(LOCK), "checkpoint_sha256": sha(checkpoint_file),
               "test_or_holdout_used_for_selection": False}
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def select():
    if SELECTION.exists():
        raise FileExistsError(SELECTION)
    lock = json.loads(LOCK.read_text()); cfg = lock["config"]
    if lock["source_hashes"]["runner"] != sha(Path(__file__)):
        raise ValueError("V48 selection source differs")
    rows = []
    for arm in ARMS:
        for index, value in enumerate(grid(arm, cfg)):
            for seed in cfg["seeds"]:
                folder = artifact(arm, index, seed, cfg)
                metrics = json.loads((folder / "metrics.json").read_text())
                checkpoint_file = folder / "checkpoint.pt"
                manifest = ROOT / cfg["source_v43_lock"] if index == reused_index(arm, cfg) else LOCK
                if (metrics["manifest_sha256"] != sha(manifest) or
                        metrics["checkpoint_sha256"] != sha(checkpoint_file) or
                        metrics["test_or_holdout_used_for_selection"] or
                        metrics["epochs_completed"] > cfg["training"]["epochs"]):
                    raise ValueError(f"V48 candidate differs: {arm}/{index}/{seed}")
                rows.append({"arm": arm, "index": index, "candidate_value": value,
                             "seed": seed, "best_validation_mse": metrics["best_validation_mse"],
                             "checkpoint_sha256": sha(checkpoint_file)})
    if len(rows) != 27:
        raise ValueError("V48 candidate matrix incomplete")
    selected = {}
    candidates = {}
    for arm in ARMS:
        scores = [statistics.mean(r["best_validation_mse"] for r in rows
                                  if r["arm"] == arm and r["index"] == index)
                  for index in range(3)]
        selected[arm] = min(range(3), key=lambda index: (scores[index], index))
        candidates[arm] = scores
    report = {"status": "PASS_GYPJ_KURAMOTO_V48_VALIDATION_SELECTION_HOLDOUT_UNREAD",
              "rows": rows, "candidate_mean_validation_mse": candidates,
              "selected_index": selected,
              "selected_value": {arm: grid(arm, cfg)[index] for arm, index in selected.items()},
              "source_hashes": {"config": sha(CONFIG), "lock": sha(LOCK),
                                "selector": sha(Path(__file__))},
              "test_or_holdout_used_for_selection": False}
    SELECTION.write_text(json.dumps(report, indent=2) + "\n")
    return report


def checkpoint(arm, index, seed, raw):
    cfg = json.loads(CONFIG.read_text())
    folder = artifact(arm, index, seed, cfg)
    file = folder / "checkpoint.pt"
    metrics = json.loads((folder / "metrics.json").read_text())
    manifest = ROOT / cfg["source_v43_lock"] if index == reused_index(arm, cfg) else LOCK
    if (metrics["manifest_sha256"] != sha(manifest) or
            metrics["checkpoint_sha256"] != sha(file) or metrics["test_or_holdout_used_for_selection"]):
        raise ValueError("V48 checkpoint source differs")
    net = model(arm, seed, raw)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    return net.double().eval(), metrics, file


def generate():
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    lock = json.loads(LOCK.read_text()); cfg = lock["config"]
    selected = json.loads(SELECTION.read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays(SYSTEM)
    if (selected["status"] != "PASS_GYPJ_KURAMOTO_V48_VALIDATION_SELECTION_HOLDOUT_UNREAD" or
            selected["source_hashes"]["lock"] != sha(LOCK) or
            lock["source_hashes"]["dataset"] != sha(dataset)):
        raise ValueError("V48 holdout source differs")
    physics = make_system(SYSTEM)
    z = np.random.default_rng(cfg["holdout_seed"]).uniform(-.3, .3, (cfg["holdout_count"], 63))
    q = np.asarray([physics.parameter_from_state(state) for state in z])
    residual = np.asarray([np.linalg.norm(physics.residual(state, parameter)) /
                           math.sqrt(physics.state_dimension) for state, parameter in zip(z, q)])
    if q.shape != z.shape or not np.isfinite(q).all() or residual.max() > cfg["holdout_max_physical_residual"]:
        raise ValueError("V48 labels invalid")
    fresh = row_hashes(q)
    overlap = {key: len(fresh & row_hashes(raw["q"][raw[key].astype(int)]))
               for key in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 63:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError("V48 input overlap")
    HOLDOUT.mkdir(parents=True)
    labels = HOLDOUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    quality = {"status": "PASS_GYPJ_KURAMOTO_V48_REAL_SOLVER_LABELS_UNEVALUATED",
               "count": len(q), "max_physical_label_residual": float(residual.max()),
               "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
               "lock_sha256": sha(LOCK), "selection_sha256": sha(SELECTION),
               "model_evaluation_started": False}
    (HOLDOUT / "label_quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return quality


def evaluate():
    if EVALUATION.exists():
        raise FileExistsError(EVALUATION)
    lock = json.loads(LOCK.read_text()); cfg = lock["config"]
    selected = json.loads(SELECTION.read_text())
    quality = json.loads((HOLDOUT / "label_quality.json").read_text())
    labels = HOLDOUT / "labels.npz"
    if (quality["status"] != "PASS_GYPJ_KURAMOTO_V48_REAL_SOLVER_LABELS_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or quality["lock_sha256"] != sha(LOCK) or
            quality["selection_sha256"] != sha(SELECTION) or any(quality["exact_input_overlaps"].values())):
        raise ValueError("V48 holdout chain differs")
    raw, _, _, _, _, _, _, _ = system_arrays(SYSTEM)
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system(SYSTEM)
    rows = []
    for seed in cfg["seeds"]:
        for arm in ("original", *ARMS):
            if arm == "original":
                net, metrics, file = prior.checkpoint("original", seed, raw)
                value = None
            else:
                index = selected["selected_index"][arm]
                net, metrics, file = checkpoint(arm, index, seed, raw)
                value = grid(arm, cfg)[index]
            with torch.no_grad():
                prediction = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                             for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = prediction * raw["z_scale"] + raw["z_mean"]
            residual = np.asarray([np.linalg.norm(physics.residual(value_state, parameter)) /
                                   math.sqrt(physics.state_dimension)
                                   for value_state, parameter in zip(state, q)])
            folder = EVALUATION / arm / str(seed)
            folder.mkdir(parents=True)
            vector = folder / "vectors.npz"
            np.savez_compressed(vector, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"arm": arm, "seed": seed, "candidate_value": value,
                         "standardized_mse": float(np.mean((prediction - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "checkpoint_sha256": sha(file), "vectors_sha256": sha(vector)})
    modes = ("original", *ARMS)
    means = {mode: {metric: statistics.mean(row[field] for row in rows if row["arm"] == mode)
                    for metric, field in (("mse", "standardized_mse"),
                                          ("residual", "physical_residual_mean"))}
             for mode in modes}
    wins = {other: {metric: sum(
        next(row for row in rows if row["arm"] == "physical" and row["seed"] == seed)[field] <
        next(row for row in rows if row["arm"] == other and row["seed"] == seed)[field]
        for seed in cfg["seeds"]) for metric, field in
        (("mse", "standardized_mse"), ("residual", "physical_residual_mean"))}
        for other in modes if other != "physical"}
    result = {"status": "GYPJ_KURAMOTO_V48_TRAIN_TIME_ALLOC_CALIBRATION_EVALUATED",
              "rows": rows, "means": means, "physical_win_counts": wins,
              "selected_index": selected["selected_index"],
              "selected_value": selected["selected_value"],
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"config": sha(CONFIG), "lock": sha(LOCK),
                                "selection": sha(SELECTION), "labels": sha(labels),
                                "label_quality": sha(HOLDOUT / "label_quality.json"),
                                "evaluator": sha(Path(__file__))}}
    (EVALUATION / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "train", "select", "generate", "evaluate"), required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--index", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.phase == "train":
        if args.arm is None or args.index is None or args.seed is None:
            parser.error("train requires --arm, --index, --seed")
        result = train(args.arm, args.index, args.seed, args.device)
    else:
        result = {"prepare": prepare, "select": select,
                  "generate": generate, "evaluate": evaluate}[args.phase]()
    print(json.dumps({key: result[key] for key in
                      ("status", "arm", "index", "seed", "best_validation_mse",
                       "selected_value", "means", "physical_win_counts") if key in result}, indent=2))


if __name__ == "__main__": main()
