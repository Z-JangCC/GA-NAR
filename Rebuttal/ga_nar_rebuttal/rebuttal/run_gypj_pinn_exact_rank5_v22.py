"""Independent PINN transfer of equal-capacity revised exact-trace geometry."""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.run_independent_pinn_paired_v13 import backbone_state, make_model
from rebuttal.torch_ieee_residual import IEEE118TorchResidual

CONFIG = ROOT / "configs/gypj_e06_pinn_exact_rank5_v22.json"
LOCK = ROOT / "configs/gypj_e06_pinn_exact_rank5_training_locked_v22.json"
PARENT = ROOT / "configs/gypj_e06_independent_pinn_paired_locked_v13.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
PHYSICAL = ROOT / "rebuttal_runs/E04J_IEEE_EXACT_TARGETS_V8/geometry_targets.npz"
RANDOM = ROOT / "rebuttal_runs/LRKZ_Q4_RANDOM_PROJECTOR_TARGETS_V14/random_projector_targets.npz"
PHYSICAL_AUDIT = ROOT / "audits/e04j_exact_targets_v8_verification.json"
RANDOM_AUDIT = ROOT / "audits/lrkz_q4_random_projector_targets_verification.json"
ORIGINAL = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_V13/original"
STATUS = "LOCKED_GYPJ_PINN_EXACT_RANK5_V22"


def targets(mode, seed):
    with np.load(PHYSICAL, allow_pickle=False) as saved:
        centers, ids, rho, physical_pi, physical_projector = (
            saved[key].copy() for key in ("centers", "center_indices", "rho", "pi", "projector"))
    if mode == "physical_exact5":
        return centers, ids, rho, physical_pi, physical_projector
    if mode != "random_exact5":
        raise ValueError(mode)
    with np.load(RANDOM, allow_pickle=False) as saved:
        if (not np.array_equal(saved["centers"], centers) or
                not np.array_equal(saved["center_indices"], ids) or
                not np.array_equal(saved["rho"], rho)):
            raise ValueError("PINN random target bank differs")
        return centers, ids, rho, saved["pi"][seed].copy(), saved["projectors"][seed].copy()


def model(mode, seed, projector, scale):
    if mode == "original":
        return make_model("original", seed, projector, scale)
    return make_model("physical", seed, projector, scale)


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = json.loads(CONFIG.read_text())
    parent = json.loads(PARENT.read_text())
    physical_audit = json.loads(PHYSICAL_AUDIT.read_text())
    random_audit = json.loads(RANDOM_AUDIT.read_text())
    raw, legacy_centers, _, _, _, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (cfg["status"] != "PRESPECIFIED_INDEPENDENT_PINN_REVISED_RANK5_EXTENSION_AFTER_V21" or
            parent["status"] != "LOCKED_E06_INDEPENDENT_PINN_THREE_WAY_V13" or
            cfg["seeds"] != parent["config"]["seeds"] or
            cfg["epochs"] != parent["config"]["epochs"] or
            cfg["adapter_scale"] != parent["config"]["adapter_scale"] or
            cfg["physics_loss_weight"] != parent["config"]["physics_loss_weight"] or
            cfg["holdout_used_for_selection"] or
            physical_audit["source_hashes"]["geometry_targets"] != sha(PHYSICAL) or
            random_audit["source_hashes"]["bank"] != sha(RANDOM)):
        raise ValueError("PINN exact-rank5 source/protocol differs")
    jobs = []
    for seed in cfg["seeds"]:
        parent_job, = (row for row in parent["jobs"] if row["seed"] == seed)
        models = []
        for mode in ("physical_exact5", "random_exact5"):
            centers, ids, rho, pi, projector = targets(mode, seed)
            if (not np.array_equal(centers, legacy_centers) or
                    not np.isin(ids, raw["train"]).all() or
                    abs(float(np.trace(projector)) - 5) > 1e-8 or
                    rho.shape != (1024,) or pi.shape != (1024, 2)):
                raise ValueError(f"PINN target contract differs: {mode}/{seed}")
            current = model(mode, seed, projector, cfg["adapter_scale"])
            if state_sha(backbone_state(current)) != parent_job["initial_backbone_sha256"]:
                raise ValueError("PINN backbone initialization differs")
            models.append(current)
        if (sum(p.numel() for p in models[0].parameters()) != parent_job["augmented_parameters"] or
                not all(torch.equal(a, b) for a, b in zip(
                    models[0].modulator.parameters(), models[1].modulator.parameters()))):
            raise ValueError("PINN adapter capacity/initialization differs")
        original_metrics = json.loads((ORIGINAL / str(seed) / "metrics.json").read_text())
        if (original_metrics["manifest_sha256"] != sha(PARENT) or
                original_metrics["extra_residual_calls"] != cfg["residual_evaluations_per_seed"] or
                original_metrics["checkpoint_sha256"] != sha(ORIGINAL / str(seed) / "checkpoint.pt")):
            raise ValueError("PINN original reference differs")
        jobs.append({"seed": seed, "initial_backbone_sha256": parent_job["initial_backbone_sha256"],
                     "original_parameters": parent_job["original_parameters"],
                     "augmented_parameters": parent_job["augmented_parameters"],
                     "original_checkpoint_sha256": original_metrics["checkpoint_sha256"]})
    lock = {"status": STATUS, "config": cfg, "jobs": jobs,
            "source_hashes": {"config": sha(CONFIG), "parent": sha(PARENT),
                              "indices": sha(INDICES), "dataset": sha(dataset),
                              "geometry": sha(geometry), "physical_targets": sha(PHYSICAL),
                              "random_targets": sha(RANDOM),
                              "physical_audit": sha(PHYSICAL_AUDIT),
                              "random_audit": sha(RANDOM_AUDIT),
                              "runner": sha(Path(__file__)),
                              "model": sha(ROOT / "rebuttal/independent_pinn_ieee_v10.py"),
                              "parent_runner": sha(ROOT / "rebuttal/run_independent_pinn_paired_v13.py"),
                              "residual": sha(ROOT / "rebuttal/torch_ieee_residual.py")},
            "test_or_holdout_used_for_selection": False,
            "submitted_appendix_j_certified": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def train(mode, seed, output, device):
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("deterministic CUDA workspace required")
    lock = json.loads(LOCK.read_text())
    cfg = lock["config"]
    if (lock["status"] != STATUS or mode not in ("physical_exact5", "random_exact5") or
            seed not in cfg["seeds"] or
            any(lock["source_hashes"][key] != sha(file) for key, file in
                (("config", CONFIG), ("parent", PARENT), ("indices", INDICES),
                 ("physical_targets", PHYSICAL), ("random_targets", RANDOM),
                 ("runner", Path(__file__)),
                 ("model", ROOT / "rebuttal/independent_pinn_ieee_v10.py"),
                 ("parent_runner", ROOT / "rebuttal/run_independent_pinn_paired_v13.py"),
                 ("residual", ROOT / "rebuttal/torch_ieee_residual.py")))):
        raise ValueError("PINN exact-rank5 training lock differs")
    folder = output / mode / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    raw, _, _, _, _, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (lock["source_hashes"]["dataset"] != sha(dataset) or
            lock["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("PINN physical data source differs")
    centers, _, rho, pi, projector = targets(mode, seed)
    with np.load(INDICES, allow_pickle=False) as saved:
        subset = saved["train_indices"].astype(int)
    job, = (row for row in lock["jobs"] if row["seed"] == seed)
    net = model(mode, seed, projector, cfg["adapter_scale"])
    if (state_sha(backbone_state(net)) != job["initial_backbone_sha256"] or
            sum(p.numel() for p in net.parameters()) != job["augmented_parameters"]):
        raise ValueError("PINN model contract differs")
    torch.manual_seed(2026111090 + seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    net = net.to(device).float()
    physics = IEEE118TorchResidual(raw["retained_output_indices"], raw["removed_output_indices"],
                                    raw["fixed_output_values"]).to(device)
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    q = raw["q"].astype(np.float64)
    val = raw["val"].astype(int)
    xv = torch.as_tensor(x[val], device=device)
    yv = torch.as_tensor(y[val], device=device)
    xc = torch.as_tensor(((centers - raw["q_mean"]) / raw["q_scale"]).astype(np.float32), device=device)
    rho_t = torch.as_tensor(rho, dtype=torch.float32, device=device)
    pi_t = torch.as_tensor(pi, dtype=torch.float32, device=device)
    z_scale = torch.as_tensor(raw["z_scale"], device=device)
    z_mean = torch.as_tensor(raw["z_mean"], device=device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"], eta_min=cfg["lr_min"])

    def val_mse():
        net.eval()
        with torch.no_grad():
            return float(np.mean([((net(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                  for i in range(0, len(xv), 256)]))

    best, best_epoch = val_mse(), -1
    best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
    calls = 0
    start_time = time.perf_counter()
    for epoch in range(cfg["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(len(subset))
        geo_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(len(centers))
        net.train()
        for step, start in enumerate(range(0, len(subset), cfg["batch_size"])):
            ids = subset[order[start:start+cfg["batch_size"]]]
            xb = torch.as_tensor(x[ids], device=device)
            yb = torch.as_tensor(y[ids], device=device)
            qb = torch.as_tensor(q[ids], dtype=torch.float64, device=device)
            optimizer.zero_grad(set_to_none=True)
            pred = net(xb)
            state = pred.to(torch.float64) * z_scale + z_mean
            loss = (pred - yb).square().mean() + cfg["physics_loss_weight"] * physics(state, qb).square().mean()
            calls += 1
            geo_ids = geo_order[(np.arange(cfg["geometry_batch_size"]) +
                                 step * cfg["geometry_batch_size"]) % len(centers)]
            _, aux = net(xc[geo_ids], return_aux=True)
            loss = (loss + cfg["lambda_rho"] * (aux["rho"] - rho_t[geo_ids]).square().mean()
                    + cfg["lambda_pi"] * .5 * (aux["pi"].clamp_min(0).sqrt()
                      - pi_t[geo_ids].clamp_min(0).sqrt()).square().sum(dim=-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite PINN exact-rank5 loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
        scheduler.step()
        score = val_mse()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in net.state_dict().items()}
    if calls != cfg["residual_evaluations_per_seed"]:
        raise ValueError("PINN physical residual call budget differs")
    folder.mkdir(parents=True)
    checkpoint = folder / "checkpoint.pt"
    torch.save({"state_dict": best_state, "mode": mode, "seed": seed, "status": STATUS}, checkpoint)
    report = {"status": STATUS, "mode": mode, "seed": seed,
              "best_validation_mse": best, "best_epoch": best_epoch,
              "epochs_completed": cfg["epochs"],
              "training_wall_sec": time.perf_counter() - start_time,
              "trainable_parameters": sum(p.numel() for p in net.parameters()),
              "extra_residual_calls": calls, "manifest_sha256": sha(LOCK),
              "checkpoint_sha256": sha(checkpoint),
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    (folder / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--mode", choices=("physical_exact5", "random_exact5"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.prepare:
        result = prepare()
        print(json.dumps({"status": result["status"], "jobs": len(result["jobs"])}, indent=2))
    else:
        if args.mode is None or args.seed is None or args.out is None:
            parser.error("--mode, --seed, --out required")
        result = train(args.mode, args.seed, args.out.resolve(), args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse")}, indent=2))


if __name__ == "__main__":
    main()
