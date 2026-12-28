"""Train paired DeepONets with an independent stable-rank4 projector."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, state_sha, system_arrays

CONFIG = ROOT / "configs/gypj_e06_ieee_stable_rank4_v25.json"
TARGET_LOCK = ROOT / "configs/gypj_e06_ieee_stable_rank4_target_locked_v25.json"
TARGETS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_STABLE_RANK4_TARGETS_V25"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
PARENT_CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
LOCK = ROOT / "configs/gypj_e06_ieee_stable_rank4_training_locked_v25.json"
STATUS = "LOCKED_GYPJ_IEEE_STABLE_RANK4_TRAINING_V25"


def target_path(mode, seed):
    if mode not in ("physical_exact4", "random_exact4"):
        raise ValueError(mode)
    return TARGETS / ("physical" if mode == "physical_exact4" else str(seed)) / "targets.npz"


def targets(mode, seed):
    with np.load(target_path(mode, seed), allow_pickle=False) as saved:
        return tuple(saved[key].copy() for key in ("centers", "rho", "pi", "projector"))


def network(mode, seed, raw, projector):
    return make_network("ieee118_acpf", "physics", seed, raw, projector)


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    cfg, parent, target_lock, target_summary = [json.loads(path.read_text()) for path in
        (CONFIG, PARENT, TARGET_LOCK, TARGETS / "summary.json")]
    if (cfg["status"] != "PRESPECIFIED_GYPJ_STABLE_PROJECTOR_EXACT_TARGET_TEST_AFTER_V24_AUDIT" or
            parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            target_lock["status"] != "LOCKED_GYPJ_IEEE_STABLE_RANK4_EXACT_TARGETS_V25" or
            target_summary["status"] != "PASS_GYPJ_IEEE_STABLE_RANK4_V25_TARGETS_READY" or
            target_summary["source_hashes"]["lock"] != sha(TARGET_LOCK) or
            cfg["holdout_used_for_selection"] or cfg["epochs"] != parent["config"]["epochs"] or
            cfg["lambda_rho"] != parent["config"]["lambda_rho"] or
            cfg["lambda_pi"] != parent["config"]["lambda_pi"]):
        raise ValueError("stable-rank4 training source differs")
    raw, legacy_centers, _, _, _, _, _, _ = system_arrays("ieee118_acpf")
    jobs = []
    for seed in cfg["seeds"]:
        parent_job, = (row for row in parent["jobs"] if row["seed"] == seed)
        models, target_hashes = [], {}
        for mode in ("physical_exact4", "random_exact4"):
            centers, rho, pi, projector = targets(mode, seed)
            if (not np.array_equal(centers, legacy_centers) or
                    rho.shape != (1024,) or pi.shape != (1024, 2) or
                    abs(float(np.trace(projector)) - 4) > 1e-8 or
                    not np.allclose(pi.sum(axis=1), 1, atol=1e-10)):
                raise ValueError(f"stable-rank4 targets differ: {mode}/{seed}")
            current = network(mode, seed, raw, projector)
            if state_sha(current.backbone.state_dict()) != parent_job["initial_backbone_sha256"]:
                raise ValueError("stable-rank4 initial backbone differs")
            models.append(current)
            target_hashes[mode] = sha(target_path(mode, seed))
        if (sum(p.numel() for p in models[0].modulator.parameters()) !=
                parent_job["adapter_parameters"] or
                not all(torch.equal(a, b) for a, b in zip(
                    models[0].modulator.parameters(), models[1].modulator.parameters()))):
            raise ValueError("stable-rank4 adapter capacity/initialization differs")
        jobs.append({"seed": seed, "target_hashes": target_hashes,
                     "initial_backbone_sha256": parent_job["initial_backbone_sha256"],
                     "adapter_parameters": parent_job["adapter_parameters"]})
    manifest = copy.deepcopy(parent)
    manifest["status"] = STATUS
    manifest["config"]["modes"] = cfg["modes"]
    manifest["config"]["scope"] = cfg["scope"]
    manifest["v25_config_sha256"] = sha(CONFIG)
    manifest["v25_parent_sha256"] = sha(PARENT)
    manifest["v25_target_lock_sha256"] = sha(TARGET_LOCK)
    manifest["v25_target_summary_sha256"] = sha(TARGETS / "summary.json")
    manifest["v25_wrapper_sha256"] = sha(Path(__file__))
    manifest["v25_jobs"] = jobs
    manifest["geometry_gate_certified"] = False
    manifest["test_or_holdout_used_for_selection"] = False
    LOCK.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train(mode, seed, output, device):
    manifest = json.loads(LOCK.read_text())
    if (manifest["status"] != STATUS or mode not in ("physical_exact4", "random_exact4") or
            seed not in manifest["config"]["seeds"] or
            manifest["v25_config_sha256"] != sha(CONFIG) or
            manifest["v25_parent_sha256"] != sha(PARENT) or
            manifest["v25_target_lock_sha256"] != sha(TARGET_LOCK) or
            manifest["v25_target_summary_sha256"] != sha(TARGETS / "summary.json") or
            manifest["v25_wrapper_sha256"] != sha(Path(__file__))):
        raise ValueError("stable-rank4 training lock changed")
    job, = (row for row in manifest["v25_jobs"] if row["seed"] == seed)
    if job["target_hashes"][mode] != sha(target_path(mode, seed)):
        raise ValueError("stable-rank4 target changed")
    original = system_arrays("ieee118_acpf")
    centers, rho, pi, projector = targets(mode, seed)

    def training_arrays(system):
        if system != "ieee118_acpf":
            raise ValueError(system)
        return original[0], centers, rho, pi, projector, *original[5:]

    def training_network(system, current_mode, current_seed, raw, current_projector):
        if (system, current_mode, current_seed) != ("ieee118_acpf", mode, seed):
            raise ValueError("unregistered stable-rank4 job")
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
    parser.add_argument("--mode", choices=("physical_exact4", "random_exact4"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.prepare:
        result = prepare()
        print(json.dumps({"status": result["status"], "jobs": len(result["v25_jobs"])}, indent=2))
    else:
        if args.out is None or args.mode is None or args.seed is None:
            parser.error("--out, --mode and --seed required")
        result = train(args.mode, args.seed, args.out.resolve(), args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse")}, indent=2))


if __name__ == "__main__":
    main()
