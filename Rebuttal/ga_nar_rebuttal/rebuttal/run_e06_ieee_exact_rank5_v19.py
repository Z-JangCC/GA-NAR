"""Train a revised exact-trace rank-5 geometry comparison on paired DeepONets."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, state_sha, system_arrays

CONFIG = ROOT / "configs/gypj_e06_ieee_exact_rank5_v19.json"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
PARENT_CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
PHYSICAL = ROOT / "rebuttal_runs/E04J_IEEE_EXACT_TARGETS_V8/geometry_targets.npz"
RANDOM = ROOT / "rebuttal_runs/LRKZ_Q4_RANDOM_PROJECTOR_TARGETS_V14/random_projector_targets.npz"
PHYSICAL_AUDIT = ROOT / "audits/e04j_exact_targets_v8_verification.json"
RANDOM_AUDIT = ROOT / "audits/lrkz_q4_random_projector_targets_verification.json"
LOCK = ROOT / "configs/gypj_e06_ieee_exact_rank5_training_locked_v19.json"
STATUS = "LOCKED_GYPJ_IEEE_EXACT_RANK5_TRAINING_V19"


def targets(mode: str, seed: int):
    with np.load(PHYSICAL, allow_pickle=False) as physical:
        centers = physical["centers"].copy()
        indices = physical["center_indices"].copy()
        rho = physical["rho"].copy()
        physical_pi = physical["pi"].copy()
        projector = physical["projector"].copy()
    if mode == "physical_exact":
        return centers, indices, rho, physical_pi, projector
    if mode != "random_exact":
        raise ValueError(mode)
    with np.load(RANDOM, allow_pickle=False) as random:
        if (not np.array_equal(random["centers"], centers) or
                not np.array_equal(random["center_indices"], indices) or
                not np.array_equal(random["rho"], rho)):
            raise ValueError("random exact-trace targets are not aligned")
        return centers, indices, rho, random["pi"][seed].copy(), random["projectors"][seed].copy()


def network(mode: str, seed: int, raw: dict, projector: np.ndarray):
    return make_network("ieee118_acpf", "physics", seed, raw, projector)


def prepare(path: Path):
    if path.exists():
        raise FileExistsError(path)
    config = json.loads(CONFIG.read_text())
    parent = json.loads(PARENT.read_text())
    physical_audit = json.loads(PHYSICAL_AUDIT.read_text())
    random_audit = json.loads(RANDOM_AUDIT.read_text())
    if (config["status"] != "PRESPECIFIED_REVISED_METHOD_EXPLORATORY_AFTER_V18" or
            config["holdout_used_for_selection"] or config["submitted_appendix_j_certified"] or
            parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            config["seeds"] != parent["config"]["seeds"] or
            config["supervised_train_count"] != parent["config"]["supervised_train_count"] or
            physical_audit["status"] != "PASS_E04J_IEEE_V8_EXACT_TRACE_TRAIN_TARGETS_NOT_CERTIFIED" or
            random_audit["status"] != "PASS_LRKZ_Q4_V14_RANDOM_PROJECTOR_TARGETS" or
            physical_audit["source_hashes"]["geometry_targets"] != sha(PHYSICAL) or
            random_audit["source_hashes"]["bank"] != sha(RANDOM)):
        raise ValueError("V19 source/protocol contract differs")
    raw, legacy_centers, _, _, _, dataset, geometry, _ = system_arrays("ieee118_acpf")
    jobs = []
    for seed in config["seeds"]:
        parent_job, = (row for row in parent["jobs"] if row["seed"] == seed)
        models = []
        for mode in ("physical_exact", "random_exact"):
            centers, indices, rho, pi, projector = targets(mode, seed)
            if (not np.array_equal(centers, legacy_centers) or
                    not np.isin(indices, raw["train"]).all() or
                    abs(float(np.trace(projector)) - 5) > 1e-8 or
                    rho.shape != (1024,) or pi.shape != (1024, 2) or
                    not np.allclose(pi.sum(axis=1), 1, atol=1e-10)):
                raise ValueError(f"V19 geometry target contract differs: {mode}/{seed}")
            model = network(mode, seed, raw, projector)
            if state_sha(model.backbone.state_dict()) != parent_job["initial_backbone_sha256"]:
                raise ValueError("V19 initial backbone differs")
            models.append(model)
        if (sum(p.numel() for p in models[0].modulator.parameters()) !=
                parent_job["adapter_parameters"] or
                not all(torch.equal(a, b) for a, b in zip(
                    models[0].modulator.parameters(), models[1].modulator.parameters()))):
            raise ValueError("V19 adapter capacity/initialization differs")
        jobs.append({"seed": seed,
                     "initial_backbone_sha256": parent_job["initial_backbone_sha256"],
                     "adapter_parameters": parent_job["adapter_parameters"],
                     "physical_projector_sha256": sha(PHYSICAL),
                     "random_projector_bank_sha256": sha(RANDOM)})
    manifest = copy.deepcopy(parent)
    manifest["status"] = STATUS
    manifest["config"]["modes"] = config["modes"]
    manifest["config"]["scope"] = config["scope"]
    manifest["v19_config_sha256"] = sha(CONFIG)
    manifest["v19_parent_sha256"] = sha(PARENT)
    manifest["v19_physical_targets_sha256"] = sha(PHYSICAL)
    manifest["v19_random_targets_sha256"] = sha(RANDOM)
    manifest["v19_physical_audit_sha256"] = sha(PHYSICAL_AUDIT)
    manifest["v19_random_audit_sha256"] = sha(RANDOM_AUDIT)
    manifest["v19_wrapper_sha256"] = sha(Path(__file__))
    manifest["v19_jobs"] = jobs
    manifest["geometry_gate_certified"] = False
    manifest["test_or_holdout_used_for_selection"] = False
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def train(path: Path, output: Path, mode: str, seed: int, device: str):
    manifest = json.loads(path.read_text())
    if (manifest["status"] != STATUS or mode not in ("physical_exact", "random_exact") or
            seed not in manifest["config"]["seeds"] or
            manifest["v19_config_sha256"] != sha(CONFIG) or
            manifest["v19_parent_sha256"] != sha(PARENT) or
            manifest["v19_physical_targets_sha256"] != sha(PHYSICAL) or
            manifest["v19_random_targets_sha256"] != sha(RANDOM) or
            manifest["v19_wrapper_sha256"] != sha(Path(__file__))):
        raise ValueError("V19 training lock differs")
    original = system_arrays("ieee118_acpf")
    centers, _, rho, pi, projector = targets(mode, seed)

    def training_arrays(system):
        if system != "ieee118_acpf":
            raise ValueError(system)
        return (original[0], centers, rho, pi, projector, *original[5:])

    def training_network(system, current_mode, current_seed, raw, current_projector):
        if (system, current_mode, current_seed) != ("ieee118_acpf", mode, seed):
            raise ValueError("unregistered V19 job")
        return network(mode, seed, raw, current_projector)

    trainer.CONFIG = PARENT_CONFIG
    trainer.INDICES = INDICES
    trainer.system_arrays = training_arrays
    trainer.make_network = training_network
    return trainer.train(path, output, mode, seed, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, default=LOCK)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("physical_exact", "random_exact"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["v19_jobs"])}, indent=2))
    else:
        if args.out is None or args.mode is None or args.seed is None:
            parser.error("--out, --mode and --seed required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.mode, args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse")}, indent=2))


if __name__ == "__main__":
    main()
