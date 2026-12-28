"""Paired training for the five missing GypJ system/backbone cells."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.physics_torch import HeatFEMTorchResidual
from ganar_lw_independent.physics_torch_kuramoto import KuramotoTorchResidual
from rebuttal.gypj_missing_backbones_v58_models import TanhPINN, VectorFNO1D, WithGANR, real_parameter_count
from rebuttal.operator_backbone_ganar_kuramoto import PairedDeepONetWithGANR
from rebuttal.run_e06_deeponet_h7 import PairedDeepONet
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays

CONFIG = ROOT / "configs/gypj_missing_backbones_v58.json"
LOCK = ROOT / "configs/gypj_missing_backbones_locked_v58.json"
RUN = ROOT / "rebuttal_runs/E06_GYPJ_MISSING_BACKBONES_V58"
TARGETS = {
    "ieee118_acpf": ROOT / "rebuttal_runs/E06_GYPJ_IEEE_STABLE_RANK4_TARGETS_V25",
    "kuramoto64": ROOT / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_TARGETS_V53/targets.npz",
    "nonlinear_heat_fem": ROOT / "rebuttal_runs/LRKZ_HEAT_REVISED_TARGETS_V51/targets.npz",
}
DEEPNET = ROOT / "rebuttal_runs/E06_DEEPONET_H7_V2/nonlinear_heat_fem/deeponet"
DEEPNET_CONFIG = ROOT / "configs/e06_deeponet_h7_locked_v2.json"


def config():
    cfg = json.loads(CONFIG.read_text())
    expected = [["nonlinear_heat_fem", "deeponet"], ["ieee118_acpf", "fno1d"],
                ["kuramoto64", "fno1d"], ["nonlinear_heat_fem", "pinn"],
                ["kuramoto64", "pinn"]]
    if (cfg["status"] != "PRESPECIFIED_GYPJ_V58_BEFORE_TRAINING_AND_HOLDOUT" or
            cfg["cells"] != expected or cfg["seeds"] != [0, 1, 2] or
            cfg["variants"] != ["original", "physical", "rank_matched_random"] or
            cfg["test_or_holdout_used_for_training_or_selection"] or
            not cfg["holdout"]["generated_after_all_checkpoints_frozen"]):
        raise ValueError("V58 protocol differs")
    return cfg


def targets(system, variant, seed):
    path = TARGETS[system]
    if system == "ieee118_acpf":
        file = path / ("physical" if variant != "rank_matched_random" else str(seed)) / "targets.npz"
        with np.load(file, allow_pickle=False) as saved:
            arrays = tuple(saved[k].copy() for k in ("center_indices", "centers", "rho", "pi", "projector"))
    else:
        with np.load(path, allow_pickle=False) as saved:
            slot = seed + 1 if variant == "rank_matched_random" else 0
            arrays = (saved["center_indices"].copy(), saved["centers"].copy(),
                      saved["rho"].copy(), saved["pi"][slot].copy(),
                      saved["projectors"][slot].copy())
    return arrays


def backbone(system, kind, seed, raw):
    cfg = config()
    torch.manual_seed(2026115800 + cfg["cells"].index([system, kind]) * 10 + seed)
    if kind == "deeponet":
        job, = (j for j in json.loads(DEEPNET_CONFIG.read_text())["jobs"]
                if j["system"] == system and j["seed"] == seed)
        net = PairedDeepONet(16, 529, "softplus", job["width"], job["rank"])
        file = DEEPNET / str(seed) / "checkpoint.pt"
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        return net
    d, m = raw["q"].shape[1], raw["z"].shape[1]
    if kind == "fno1d":
        return VectorFNO1D(d, m)
    return TanhPINN(d, m)


def network(system, kind, variant, seed, raw):
    base = backbone(system, kind, seed, raw)
    if variant == "original":
        return base
    _, _, _, _, projector = targets(system, variant, seed)
    cfg = config()["training"]
    scale = cfg[f"adapter_scale_{kind}"]
    torch.manual_seed(2026115900 + config()["cells"].index([system, kind]) * 10 + seed)
    if kind == "deeponet":
        net = PairedDeepONetWithGANR(base, projector, adapter_scale=scale)
        for p in net.backbone.parameters():
            p.requires_grad_(True)
        for p in net.backbone.anchor.parameters():
            p.requires_grad_(False)
    else:
        net = WithGANR(base, projector, kind, scale)
    return net


def sources(cfg):
    files = {"config": CONFIG, "trainer": Path(__file__),
             "model": ROOT / "rebuttal/gypj_missing_backbones_v58_models.py",
             "deepnet_config": DEEPNET_CONFIG}
    for system in {cell[0] for cell in cfg["cells"]}:
        files[f"dataset:{system}"] = system_arrays(system)[5]
        if system == "ieee118_acpf":
            for slot in ("physical", "0", "1", "2"):
                files[f"targets:{system}:{slot}"] = TARGETS[system] / slot / "targets.npz"
        else:
            files[f"targets:{system}"] = TARGETS[system]
    for seed in cfg["seeds"]:
        files[f"deepnet:{seed}"] = DEEPNET / str(seed) / "checkpoint.pt"
    return files


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg = config()
    jobs = []
    for system, kind in cfg["cells"]:
        raw, *_ = system_arrays(system)
        for seed in cfg["seeds"]:
            built = {variant: network(system, kind, variant, seed, raw)
                     for variant in cfg["variants"]}
            for variant in cfg["variants"][1:]:
                ids, centers, rho, pi, projector = targets(system, variant, seed)
                if (not np.array_equal(centers, raw["q"][ids]) or
                        not np.isin(ids, raw["train"]).all() or
                        np.intersect1d(ids, raw["val"]).size or
                        np.intersect1d(ids, raw["test"]).size or
                        abs(np.trace(projector) - round(np.trace(projector))) > 1e-7 or
                        rho.shape != (len(ids),) or pi.shape != (len(ids), 2)):
                    raise ValueError(f"V58 geometry source invalid: {system}/{variant}/{seed}")
            if (real_parameter_count(built["physical"]) !=
                    real_parameter_count(built["rank_matched_random"]) or
                    state_sha(built["physical"].backbone.state_dict()) !=
                    state_sha(built["rank_matched_random"].backbone.state_dict()) or
                    state_sha(built["original"].state_dict()) !=
                    state_sha(built["physical"].backbone.state_dict())):
                raise ValueError(f"V58 capacity/init mismatch: {system}/{kind}/{seed}")
            jobs.append({"system": system, "kind": kind, "seed": seed,
                         "original_parameters": real_parameter_count(built["original"]),
                         "adapted_parameters": real_parameter_count(built["physical"]),
                         "initial_backbone_sha256": state_sha(built["original"].state_dict())})
    lock = {"status": "LOCKED_GYPJ_MISSING_BACKBONES_V58_UNTRAINED",
            "config": cfg, "jobs": jobs,
            "source_hashes": {name: sha(path) for name, path in sources(cfg).items()},
            "test_or_holdout_used_for_training_or_selection": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def checked():
    cfg = config()
    lock = json.loads(LOCK.read_text())
    if (lock["status"] != "LOCKED_GYPJ_MISSING_BACKBONES_V58_UNTRAINED" or
            lock["config"] != cfg or len(lock["jobs"]) != 15 or
            any(lock["source_hashes"][name] != sha(path)
                for name, path in sources(cfg).items())):
        raise ValueError("V58 source lock changed")
    return cfg, lock


def residual_module(system, raw):
    if system == "nonlinear_heat_fem":
        return HeatFEMTorchResidual(raw["z_mean"], raw["z_scale"])
    if system == "kuramoto64":
        return KuramotoTorchResidual(raw["z_mean"], raw["z_scale"])
    raise ValueError(system)


def train(system, kind, variant, seed, device):
    cfg, lock = checked()
    if [system, kind] not in cfg["cells"] or variant not in cfg["variants"] or seed not in cfg["seeds"]:
        raise ValueError("V58 unregistered job")
    out = RUN / system / kind / variant / str(seed)
    if out.exists():
        raise FileExistsError(out)
    raw, *_ = system_arrays(system)
    row, = (job for job in lock["jobs"] if job["system"] == system and
            job["kind"] == kind and job["seed"] == seed)
    model = network(system, kind, variant, seed, raw)
    base = model if variant == "original" else model.backbone
    if state_sha(base.state_dict()) != row["initial_backbone_sha256"]:
        raise ValueError("V58 initial backbone changed")
    torch.set_num_threads(2)
    model = model.to(device).float()
    spec = cfg["training"]
    train_ids = np.random.default_rng(20261158).permutation(raw["train"].astype(int))[:spec["train_count"]]
    val_ids = raw["val"].astype(int)
    x = torch.as_tensor((raw["q"] - raw["q_mean"]) / raw["q_scale"], dtype=torch.float32, device=device)
    y = torch.as_tensor((raw["z"] - raw["z_mean"]) / raw["z_scale"], dtype=torch.float32, device=device)
    q = torch.as_tensor(raw["q"], dtype=torch.float32, device=device)
    if variant != "original":
        ids, centers, rho, pi, _ = targets(system, variant, seed)
        xc = torch.as_tensor((centers - raw["q_mean"]) / raw["q_scale"],
                             dtype=torch.float32, device=device)
        rt = torch.as_tensor(rho, dtype=torch.float32, device=device)
        pt = torch.as_tensor(pi, dtype=torch.float32, device=device)
    physics = residual_module(system, raw) if kind == "pinn" else None
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                  lr=spec["learning_rate"], weight_decay=spec["weight_decay"])

    def validation():
        model.eval()
        with torch.no_grad():
            return float(np.mean([((model(x[chunk]) - y[chunk]).square().mean().item())
                                  for chunk in np.array_split(val_ids, math.ceil(len(val_ids) / 256))]))

    best, best_epoch = validation(), -1
    best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    start = time.perf_counter()
    physics_calls = 0
    for epoch in range(spec["epochs"]):
        order = np.random.default_rng(seed * 1000003 + epoch).permutation(train_ids)
        geometry_order = np.random.default_rng(seed * 1000003 + epoch + 700001).permutation(
            len(xc) if variant != "original" else 1)
        model.train()
        for step, offset in enumerate(range(0, len(order), spec["batch_size"])):
            batch = order[offset:offset + spec["batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x[batch])
            loss = (pred - y[batch]).square().mean()
            if physics is not None:
                n = spec["pinn_collocation_batch_size"]
                residual = physics(pred[:n], q[batch[:n]])
                loss = loss + spec["pinn_residual_weight"] * residual.square().mean()
                physics_calls += n
            if variant != "original":
                cidx = geometry_order[(np.arange(spec["geometry_batch_size"]) +
                                       step * spec["geometry_batch_size"]) % len(xc)]
                _, aux = model(xc[cidx], return_aux=True)
                loss = (loss + spec["rho_loss_weight"] *
                        (aux["rho"] - rt[cidx]).square().mean() +
                        spec["pi_loss_weight"] * .5 *
                        (aux["pi"].clamp_min(0).sqrt() - pt[cidx].clamp_min(0).sqrt())
                        .square().sum(-1).mean())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"V58 nonfinite loss: {system}/{kind}/{variant}/{seed}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
            optimizer.step()
        score = validation()
        if score < best:
            best, best_epoch = score, epoch
            best_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    out.mkdir(parents=True)
    file = out / "checkpoint.pt"
    torch.save({"state_dict": best_state, "system": system, "kind": kind,
                "variant": variant, "seed": seed}, file)
    report = {"status": "GYPJ_V58_VALIDATION_SELECTED_CHECKPOINT",
              "system": system, "kind": kind, "variant": variant, "seed": seed,
              "best_validation_mse": best, "best_epoch": best_epoch,
              "epochs_completed": spec["epochs"], "physics_residual_sample_calls": physics_calls,
              "trainable_real_parameters": real_parameter_count(model),
              "training_seconds": time.perf_counter() - start,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"lock": sha(LOCK), "checkpoint": sha(file)}}
    (out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--system")
    parser.add_argument("--kind")
    parser.add_argument("--variant")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = (prepare() if args.prepare else
              train(args.system, args.kind, args.variant, args.seed, args.device))
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "kind", "variant", "seed", "best_validation_mse",
                       "training_seconds") if key in result}, indent=2))


if __name__ == "__main__":
    main()
