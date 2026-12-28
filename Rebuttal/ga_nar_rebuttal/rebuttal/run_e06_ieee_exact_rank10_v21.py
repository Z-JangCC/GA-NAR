"""Train paired rank-10 exact-trace DeepONet controls for GypJ."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, state_sha, system_arrays

CONFIG = ROOT / "configs/gypj_e06_ieee_exact_rank10_v21.json"
TARGET_LOCK = ROOT / "configs/gypj_e06_ieee_exact_rank10_target_locked_v21.json"
TARGETS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_EXACT_RANK10_TARGETS_V21"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
PARENT_CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
LOCK = ROOT / "configs/gypj_e06_ieee_exact_rank10_training_locked_v21.json"
STATUS = "LOCKED_GYPJ_IEEE_EXACT_RANK10_TRAINING_V21"


def target_path(mode, seed):
    return TARGETS / ("physical" if mode == "physical_exact10" else str(seed)) / "targets.npz"


def targets(mode, seed):
    if mode not in ("physical_exact10", "random_exact10"):
        raise ValueError(mode)
    with np.load(target_path(mode, seed), allow_pickle=False) as saved:
        return tuple(saved[key].copy() for key in ("centers", "rho", "pi", "projector"))


def network(mode, seed, raw, projector):
    return make_network("ieee118_acpf", "physics", seed, raw, projector)


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    config = json.loads(CONFIG.read_text())
    parent = json.loads(PARENT.read_text())
    target_lock = json.loads(TARGET_LOCK.read_text())
    target_summary = json.loads((TARGETS / "summary.json").read_text())
    if (config["status"] != "PRESPECIFIED_RANK_ESTIMATOR_DISCRIMINATION_AFTER_V19" or
            parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            target_lock["status"] != "LOCKED_GYPJ_IEEE_EXACT_RANK10_TARGETS_V21" or
            target_summary["status"] != "PASS_GYPJ_IEEE_EXACT_RANK10_V21_TARGETS_READY" or
            target_summary["source_hashes"]["lock"] != sha(TARGET_LOCK) or
            config["holdout_used_for_selection"] or
            config["epochs"] != parent["config"]["epochs"] or
            config["lambda_rho"] != parent["config"]["lambda_rho"] or
            config["lambda_pi"] != parent["config"]["lambda_pi"]):
        raise ValueError("rank-10 training source differs")
    raw, legacy_centers, _, _, _, dataset, geometry, _ = system_arrays("ieee118_acpf")
    jobs = []
    for seed in config["seeds"]:
        parent_job, = (job for job in parent["jobs"] if job["seed"] == seed)
        models = []
        target_hashes = {}
        for mode in ("physical_exact10", "random_exact10"):
            centers, rho, pi, projector = targets(mode, seed)
            if (not np.array_equal(centers, legacy_centers) or
                    rho.shape != (1024,) or pi.shape != (1024, 2) or
                    abs(float(np.trace(projector)) - 10) > 1e-8 or
                    not np.allclose(pi.sum(axis=1), 1, atol=1e-10)):
                raise ValueError(f"rank-10 targets differ: {mode}/{seed}")
            model = network(mode, seed, raw, projector)
            if state_sha(model.backbone.state_dict()) != parent_job["initial_backbone_sha256"]:
                raise ValueError("rank-10 initial backbone differs")
            models.append(model)
            target_hashes[mode] = sha(target_path(mode, seed))
        if (sum(p.numel() for p in models[0].modulator.parameters()) !=
                parent_job["adapter_parameters"] or
                not all(torch.equal(a, b) for a, b in zip(
                    models[0].modulator.parameters(), models[1].modulator.parameters()))):
            raise ValueError("rank-10 capacity/adapter initialization differs")
        jobs.append({"seed": seed, "target_hashes": target_hashes,
                     "initial_backbone_sha256": parent_job["initial_backbone_sha256"],
                     "adapter_parameters": parent_job["adapter_parameters"]})
    manifest = copy.deepcopy(parent)
    manifest["status"] = STATUS
    manifest["config"]["modes"] = config["modes"]
    manifest["config"]["scope"] = config["scope"]
    manifest["v21_config_sha256"] = sha(CONFIG)
    manifest["v21_parent_sha256"] = sha(PARENT)
    manifest["v21_target_lock_sha256"] = sha(TARGET_LOCK)
    manifest["v21_target_summary_sha256"] = sha(TARGETS / "summary.json")
    manifest["v21_wrapper_sha256"] = sha(Path(__file__))
    manifest["v21_jobs"] = jobs
    manifest["geometry_gate_certified"] = False
    manifest["test_or_holdout_used_for_selection"] = False
    LOCK.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train(mode, seed, output, device):
    manifest = json.loads(LOCK.read_text())
    if (manifest["status"] != STATUS or mode not in ("physical_exact10", "random_exact10") or
            seed not in manifest["config"]["seeds"] or
            manifest["v21_config_sha256"] != sha(CONFIG) or
            manifest["v21_parent_sha256"] != sha(PARENT) or
            manifest["v21_target_lock_sha256"] != sha(TARGET_LOCK) or
            manifest["v21_target_summary_sha256"] != sha(TARGETS / "summary.json") or
            manifest["v21_wrapper_sha256"] != sha(Path(__file__))):
        raise ValueError("rank-10 training lock changed")
    job, = (row for row in manifest["v21_jobs"] if row["seed"] == seed)
    if job["target_hashes"][mode] != sha(target_path(mode, seed)):
        raise ValueError("rank-10 target changed")
    original = system_arrays("ieee118_acpf")
    centers, rho, pi, projector = targets(mode, seed)

    def training_arrays(system):
        if system != "ieee118_acpf":
            raise ValueError(system)
        return original[0], centers, rho, pi, projector, *original[5:]

    def training_network(system, current_mode, current_seed, raw, current_projector):
        if (system, current_mode, current_seed) != ("ieee118_acpf", mode, seed):
            raise ValueError("unregistered rank-10 job")
        return network(mode, seed, raw, current_projector)

    trainer.CONFIG = PARENT_CONFIG
    trainer.INDICES = INDICES
    trainer.system_arrays = training_arrays
    trainer.make_network = training_network
    return trainer.train(LOCK, output, mode, seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("physical_exact10", "random_exact10"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.prepare:
        result = prepare()
        print(json.dumps({"status": result["status"], "jobs": len(result["v21_jobs"])}, indent=2))
    else:
        if args.out is None or args.mode is None or args.seed is None:
            parser.error("--out, --mode and --seed required")
        result = train(args.mode, args.seed, args.out.resolve(), args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse")}, indent=2))


if __name__ == "__main__":
    main()
