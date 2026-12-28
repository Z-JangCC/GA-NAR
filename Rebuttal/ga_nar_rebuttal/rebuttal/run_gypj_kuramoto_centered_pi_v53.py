"""Matched rank-1 GANR plugins on frozen trained Kuramoto DeepONets."""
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
from rebuttal.operator_backbone_ganar_centered_pi import PairedDeepONetWithCenteredPi
from rebuttal.run_e06_joint_operator import ROOT, initial_backbone, sha, state_sha, system_arrays

CONFIG = ROOT / "configs/gypj_kuramoto_centered_pi_v53.json"
LOCK = ROOT / "configs/gypj_kuramoto_centered_pi_locked_v53.json"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_CENTERED_PI_V53"
HOLDOUT = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_CENTERED_PI_HOLDOUT_V53"
EVALUATION = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_CENTERED_PI_EVAL_V53"
TARGETS = ROOT / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_TARGETS_V53/targets.npz"
VARIANTS = ("physical", "rank_matched_random", "physical_projector_uniform_target",
            "physical_projector_shuffled_target")
SYSTEM = "kuramoto64"


def source():
    cfg = json.loads(CONFIG.read_text())
    parent = ROOT / cfg["parent_manifest"]
    target_audit = ROOT / cfg["target_audit"]
    gate = ROOT / cfg["source_gate"]
    original_dir = ROOT / cfg["original_checkpoint_root"]
    raw, _, _, _, _, dataset, _, _ = system_arrays(SYSTEM)
    with np.load(TARGETS, allow_pickle=False) as saved:
        ids, centers, rho, pi, projectors = (saved[key].copy() for key in
                                               ("center_indices", "centers", "rho", "pi", "projectors"))
    return cfg, parent, target_audit, gate, original_dir, raw, dataset, ids, centers, rho, pi, projectors


def variant_arrays(variant: str, seed: int):
    cfg, _, _, _, _, raw, _, ids, centers, rho, pi, projectors = source()
    if variant not in VARIANTS or seed not in cfg["seeds"]:
        raise ValueError("unregistered V53 arm")
    slot = seed + 1 if variant == "rank_matched_random" else 0
    if variant == "physical_projector_uniform_target":
        target_pi = np.full_like(pi[0], .5)
    elif variant == "physical_projector_shuffled_target":
        order = np.random.default_rng(cfg["shuffle_seed_by_model_seed"][seed]).permutation(len(ids))
        target_pi = pi[0][order]
    else:
        target_pi = pi[slot]
    if (ids.shape != (512,) or centers.shape != (512, 63) or rho.shape != (512,) or
            not np.array_equal(centers, raw["q"][ids]) or
            not np.isin(ids, raw["train"]).all() or
            np.intersect1d(ids, raw["val"]).size or np.intersect1d(ids, raw["test"]).size or
            abs(float(np.trace(projectors[slot])) - 1) > 1e-8 or
            not np.allclose(target_pi.sum(axis=1), 1, atol=1e-10)):
        raise ValueError("V53 rank-1 targets do not match the GypJ data split")
    return ids, centers, rho, target_pi, projectors[slot]


def original_checkpoint(seed: int, raw: dict):
    cfg = json.loads(CONFIG.read_text())
    file = ROOT / cfg["original_checkpoint_root"] / str(seed) / "checkpoint.pt"
    metrics = json.loads((file.parent / "metrics.json").read_text())
    parent = ROOT / cfg["parent_manifest"]
    if (metrics["manifest_sha256"] != sha(parent) or
            metrics["checkpoint_sha256"] != sha(file) or
            metrics["test_or_holdout_used_for_selection"]):
        raise ValueError("V53 original checkpoint differs")
    net = initial_backbone(SYSTEM, seed, raw)
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    return net, metrics, file


def model(variant: str, seed: int, raw: dict):
    _, _, _, pi, projector = variant_arrays(variant, seed)
    backbone, original_metrics, original_file = original_checkpoint(seed, raw)
    torch.manual_seed(2026111160 + seed)
    net = PairedDeepONetWithCenteredPi(
        backbone, projector, train_pi_mean=float(pi[:, 0].mean()),
        adapter_scale=json.loads(CONFIG.read_text())["shared_adapter_scale"])
    return net, original_metrics, original_file


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg, parent_path, audit_path, gate_path, original_dir, raw, dataset, *_ = source()
    parent, audit, gate = (json.loads(path.read_text()) for path in
                           (parent_path, audit_path, gate_path))
    prior_mechanism = json.loads((ROOT / cfg["prior_mechanism_audit"]).read_text())
    if (cfg["status"] != "LOCKED_GYPJ_KURAMOTO_CENTERED_PI_V53_BEFORE_TRAINING_AND_HOLDOUT" or
            cfg["variants"] != list(VARIANTS) or cfg["seeds"] != [0, 1, 2] or
            cfg["test_or_holdout_used_for_selection"] or not cfg["all_arms_and_seeds_required"] or
            cfg["shuffle_seed_by_model_seed"] != [2026115300, 2026115301, 2026115302] or
            cfg["shared_adapter_scale"] != .1 or cfg["rho_loss_weight"] != .01 or
            cfg["pi_loss_weight"] != .01 or cfg["epochs"] != 400 or cfg["patience"] != 400 or
            audit["status"] != "PASS_LRKZ_V53_KURAMOTO_MATCHED_PASSED_GATE_TARGETS" or
            audit["source_hashes"]["targets"] != sha(TARGETS) or
            gate["status"] != "LRKZ_V50_REVISED_NUMERIC_GATE_PASS" or
            gate["rank"] != 1 or not gate["all_numeric_pass"] or
            prior_mechanism["status"] != "PASS_GYPJ_KURAMOTO_V51_BOUNDED_MAP_NEGATIVE_AND_V50_FAILURE_AUDIT" or
            parent["source_hashes"][f"{SYSTEM}:dataset"] != sha(dataset)):
        raise ValueError("V53 source or locked protocol differs")
    records = []
    for seed in cfg["seeds"]:
        original, metrics, file = original_checkpoint(seed, raw)
        job, = (row for row in parent["jobs"] if row["system"] == SYSTEM and row["seed"] == seed)
        initialized = [model(variant, seed, raw)[0] for variant in VARIANTS]
        if (metrics["initial_backbone_state_sha256"] != job["initial_backbone_state_sha256"] or
                any(state_sha(net.backbone.state_dict()) != state_sha(original.state_dict())
                    for net in initialized) or
                not all(torch.equal(a, b) for left, right in zip(initialized, initialized[1:])
                        for a, b in zip(left.modulator.parameters(), right.modulator.parameters())) or
                len({sum(p.numel() for p in net.modulator.parameters()) for net in initialized}) != 1):
            raise ValueError("V53 initial DeepONet backbone or adapters differ")
        records.append({"seed": seed, "original_checkpoint_sha256": sha(file),
                        "frozen_backbone_sha256": state_sha(original.state_dict()),
                        "original_parameters": job["baseline_trainable_parameters"],
                        "adapter_parameters": sum(p.numel() for p in initialized[0].modulator.parameters()),
                        "shuffle_permutation_sha256": hashlib.sha256(np.ascontiguousarray(
                            np.random.default_rng(cfg["shuffle_seed_by_model_seed"][seed]).permutation(512)).view(np.uint8)).hexdigest()})
    lock = {"status": "LOCKED_GYPJ_KURAMOTO_CENTERED_PI_V53",
            "config": cfg, "records": records,
            "source_hashes": {"config": sha(CONFIG), "parent": sha(parent_path),
                              "targets": sha(TARGETS), "target_audit": sha(audit_path),
                              "gate": sha(gate_path), "dataset": sha(dataset),
                              "runner": sha(Path(__file__)),
                              "prior_mechanism": sha(ROOT / cfg["prior_mechanism_audit"]),
                              "wrapper": sha(ROOT / "rebuttal/operator_backbone_ganar_centered_pi.py")},
            "test_or_holdout_used_for_selection": False,
            "submitted_appendix_j_certified": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def train(variant: str, seed: int, device: str):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("CUBLAS_WORKSPACE_CONFIG=:4096:8 required")
    lock = json.loads(LOCK.read_text())
    cfg, parent_path, audit_path, gate_path, _, raw, dataset, *_ = source()
    if (lock["status"] != "LOCKED_GYPJ_KURAMOTO_CENTERED_PI_V53" or
            variant not in VARIANTS or seed not in cfg["seeds"] or
            any(lock["source_hashes"][key] != sha(path) for key, path in
                (("config", CONFIG), ("parent", parent_path), ("targets", TARGETS),
                 ("target_audit", audit_path), ("gate", gate_path),
                 ("dataset", dataset), ("runner", Path(__file__)),
                 ("wrapper", ROOT / "rebuttal/operator_backbone_ganar_centered_pi.py")))):
        raise ValueError("V53 source changed after lock")
    folder = TRAINING / variant / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    ids, centers, rho, pi, _ = variant_arrays(variant, seed)
    net, original_metrics, original_file = model(variant, seed, raw)
    record, = (r for r in lock["records"] if r["seed"] == seed)
    if (record["original_checkpoint_sha256"] != sha(original_file) or
            record["frozen_backbone_sha256"] != state_sha(net.backbone.state_dict()) or
            sum(p.numel() for p in net.modulator.parameters()) != record["adapter_parameters"]):
        raise ValueError("V53 trained backbone or capacity differs")
    torch.manual_seed(2026111170 + seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    net = net.to(device).float()
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    xv = torch.as_tensor(x[raw["val"].astype(int)], device=device)
    yv = torch.as_tensor(y[raw["val"].astype(int)], device=device)
    xc = torch.as_tensor(((centers - raw["q_mean"]) / raw["q_scale"]).astype(np.float32), device=device)
    rho_t = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_t = torch.as_tensor(pi, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(net.modulator.parameters(), lr=cfg["learning_rate"],
                                  weight_decay=cfg["weight_decay"])

    def val_mse():
        net.eval()
        with torch.no_grad():
            return float(np.mean([((net(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                  for i in range(0, len(xv), 256)]))

    best, best_epoch = val_mse(), -1
    best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
    started = time.perf_counter()
    epochs_completed = 0
    for epoch in range(cfg["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(raw["train"]))
        geometry_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(centers))
        net.train()
        for step, begin in enumerate(range(0, len(raw["train"]), cfg["batch_size"])):
            train_ids = raw["train"][order[begin:begin+cfg["batch_size"]]].astype(int)
            geo_ids = geometry_order[(np.arange(cfg["geometry_batch_size"]) +
                                      step * cfg["geometry_batch_size"]) % len(centers)]
            optimizer.zero_grad(set_to_none=True)
            pred = net(torch.as_tensor(x[train_ids], device=device))
            _, aux = net(xc[geo_ids], return_aux=True)
            loss = ((pred - torch.as_tensor(y[train_ids], device=device)).square().mean()
                    + cfg["rho_loss_weight"] * (aux["rho"] - rho_t[geo_ids]).square().mean()
                    + cfg["pi_loss_weight"] * .5 * (aux["pi"].clamp_min(0).sqrt() -
                      pi_t[geo_ids].clamp_min(0).sqrt()).square().sum(dim=-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("V53 nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.modulator.parameters(), 1.0)
            optimizer.step()
        epochs_completed = epoch + 1
        score = val_mse()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
        elif epoch - best_epoch >= cfg["patience"]:
            break
    folder.mkdir(parents=True)
    checkpoint_path = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "variant": variant, "seed": seed,
                "status": "LOCKED_GYPJ_KURAMOTO_CENTERED_PI_V53"}, checkpoint_path)
    report = {"status": "LOCKED_GYPJ_KURAMOTO_CENTERED_PI_V53",
              "variant": variant, "seed": seed, "best_validation_mse": best,
              "best_epoch": best_epoch, "epochs_completed": epochs_completed,
              "training_wall_sec": time.perf_counter() - started,
              "trainable_parameters": sum(p.numel() for p in net.modulator.parameters()),
              "total_parameters": sum(p.numel() for p in net.parameters()),
              "frozen_backbone_sha256": record["frozen_backbone_sha256"],
              "original_checkpoint_sha256": sha(original_file),
              "manifest_sha256": sha(LOCK), "checkpoint_sha256": sha(checkpoint_path),
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def row_hashes(rows):
    return {hashlib.sha256(np.ascontiguousarray(row).view(np.uint8)).hexdigest() for row in rows}


def generate_holdout():
    if HOLDOUT.exists():
        raise FileExistsError(HOLDOUT)
    lock = json.loads(LOCK.read_text())
    cfg, _, _, _, _, raw, dataset, *_ = source()
    for variant in VARIANTS:
        for seed in cfg["seeds"]:
            if not (TRAINING / variant / str(seed) / "metrics.json").exists():
                raise ValueError("V53 holdout requires all nine frozen models")
    physics = make_system(SYSTEM)
    z = np.random.default_rng(cfg["holdout_seed"]).uniform(-.3, .3, (cfg["holdout_count"], 63))
    q = np.asarray([physics.parameter_from_state(state) for state in z])
    residual = np.asarray([np.linalg.norm(physics.residual(state, parameter)) /
                           math.sqrt(physics.state_dimension) for state, parameter in zip(z, q)])
    if (q.shape != z.shape or not np.isfinite(q).all() or
            residual.max() > cfg["holdout_max_physical_residual"]):
        raise ValueError("V53 new physical labels invalid")
    fresh = row_hashes(q)
    overlap = {key: len(fresh & row_hashes(raw["q"][raw[key].astype(int)]))
               for key in ("train", "val", "test")}
    for file in sorted((ROOT / "rebuttal_runs").glob("**/labels.npz")):
        with np.load(file, allow_pickle=False) as saved:
            if "q" in saved and saved["q"].ndim == 2 and saved["q"].shape[1] == 63:
                overlap[str(file.relative_to(ROOT))] = len(fresh & row_hashes(saved["q"]))
    if len(fresh) != len(q) or any(overlap.values()):
        raise ValueError("V53 holdout input overlaps prior data")
    HOLDOUT.mkdir(parents=True)
    labels = HOLDOUT / "labels.npz"
    np.savez_compressed(labels, q=q, z=z)
    quality = {"status": "PASS_GYPJ_KURAMOTO_CENTERED_PI_V53_HOLDOUT_UNEVALUATED",
               "count": len(q), "max_physical_label_residual": float(residual.max()),
               "exact_input_overlaps": overlap, "labels_sha256": sha(labels),
               "lock_sha256": sha(LOCK), "dataset_sha256": sha(dataset),
               "model_evaluation_started": False}
    (HOLDOUT / "label_quality.json").write_text(json.dumps(quality, indent=2) + "\n")
    return quality


def checkpoint(variant: str, seed: int, raw: dict):
    if variant == "original":
        net, metrics, path = original_checkpoint(seed, raw)
    else:
        path = TRAINING / variant / str(seed) / "checkpoint.pt"
        metrics = json.loads((path.parent / "metrics.json").read_text())
        if metrics["manifest_sha256"] != sha(LOCK):
            raise ValueError("V53 model training lock differs")
        net, _, _ = model(variant, seed, raw)
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    if metrics["checkpoint_sha256"] != sha(path) or metrics["test_or_holdout_used_for_selection"]:
        raise ValueError("V53 checkpoint changed")
    return net.double().eval(), metrics, path


def evaluate():
    if EVALUATION.exists():
        raise FileExistsError(EVALUATION)
    cfg, _, _, _, _, raw, dataset, *_ = source()
    lock = json.loads(LOCK.read_text())
    quality = json.loads((HOLDOUT / "label_quality.json").read_text())
    labels = HOLDOUT / "labels.npz"
    if (quality["status"] != "PASS_GYPJ_KURAMOTO_CENTERED_PI_V53_HOLDOUT_UNEVALUATED" or
            quality["labels_sha256"] != sha(labels) or quality["lock_sha256"] != sha(LOCK) or
            quality["dataset_sha256"] != sha(dataset) or
            any(quality["exact_input_overlaps"].values()) or lock["source_hashes"]["config"] != sha(CONFIG)):
        raise ValueError("V53 holdout and source lock changed")
    with np.load(labels, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    y = (z - raw["z_mean"]) / raw["z_scale"]
    physics = make_system(SYSTEM)
    rows = []
    for seed in cfg["seeds"]:
        for variant in ("original", *VARIANTS):
            net, metrics, path = checkpoint(variant, seed, raw)
            with torch.no_grad():
                pred = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                       for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = pred * raw["z_scale"] + raw["z_mean"]
            residual = np.asarray([np.linalg.norm(physics.residual(value, parameter)) /
                                   math.sqrt(physics.state_dimension) for value, parameter in zip(state, q)])
            folder = EVALUATION / variant / str(seed)
            folder.mkdir(parents=True)
            vector = folder / "vectors.npz"
            np.savez_compressed(vector, prediction_std=pred, physical_prediction=state,
                                residual_per_sample=residual)
            rows.append({"seed": seed, "variant": variant,
                         "standardized_mse": float(np.mean((pred - y) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "total_parameters": metrics.get("total_parameters", metrics["trainable_parameters"]),
                         "training_wall_sec": metrics["training_wall_sec"],
                         "best_epoch": metrics["best_epoch"],
                         "checkpoint_sha256": sha(path), "vectors_sha256": sha(vector)})
    summary = {}
    for variant in ("original", *VARIANTS):
        group = [row for row in rows if row["variant"] == variant]
        summary[variant] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                            "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                            "trainable_parameters": group[0]["trainable_parameters"],
                            "total_parameters": group[0]["total_parameters"]}
    paired = []
    for seed in cfg["seeds"]:
        group = {row["variant"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed, **{
            f"physical_minus_{other}_{metric}": group["physical"][field] - group[other][field]
            for other in ("original", "rank_matched_random", "physical_projector_uniform_target",
                          "physical_projector_shuffled_target")
            for metric, field in (("mse", "standardized_mse"), ("residual", "physical_residual_mean"))}})
    result = {"status": "GYPJ_KURAMOTO_CENTERED_PI_V53_EVALUATED_EXPLORATORY",
              "rows": rows, "summary": summary, "paired": paired,
              "holdout_count": len(q), "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "labels": sha(labels),
                                "label_quality": sha(HOLDOUT / "label_quality.json"),
                                "config": sha(CONFIG), "runner": sha(Path(__file__))}}
    (EVALUATION / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("prepare", "train", "holdout", "evaluate"), required=True)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.phase == "prepare":
        result = prepare()
    elif args.phase == "train":
        if args.variant is None or args.seed is None:
            parser.error("train requires --variant and --seed")
        result = train(args.variant, args.seed, args.device)
    elif args.phase == "holdout":
        result = generate_holdout()
    else:
        result = evaluate()
    print(json.dumps({key: result[key] for key in
                      ("status", "best_validation_mse", "count", "summary") if key in result}, indent=2))


if __name__ == "__main__":
    main()
