"""Train physical/random DeepONets with manuscript-consistent response targets."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.run_e06_joint_operator import ROOT, make_network as factory, sha, state_sha, system_arrays as arrays
from rebuttal.run_e06_same_backbone import generic_projector

CONFIG = ROOT / "configs/gypj_e06_ieee_dimension_corrected_v18.json"
TARGET_LOCK = ROOT / "configs/gypj_e06_ieee_dimension_corrected_target_locked_v18.json"
TARGETS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_DIMENSION_CORRECTED_TARGETS_V18"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
PARENT_CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
LOCK = ROOT / "configs/gypj_e06_ieee_dimension_corrected_training_locked_v18.json"
STATUS = "LOCKED_E06_IEEE_DIMENSION_CORRECTED_TRAINING_V18"

def target_path(mode, seed):
    return (TARGETS / "physical" / "targets.npz" if mode == "physical_corrected"
            else TARGETS / "random" / str(seed) / "targets.npz")

def make_mode(mode, seed, raw, projector):
    return factory("ieee118_acpf", "physics" if mode == "physical_corrected" else "generic",
                   seed, raw, projector)

def prepare(path):
    if path.exists():
        raise FileExistsError(path)
    parent = json.loads(PARENT.read_text())
    config = json.loads(CONFIG.read_text())
    target_summary = json.loads((TARGETS / "summary.json").read_text())
    if (parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            target_summary["status"] != "E06_IEEE_DIMENSION_CORRECTED_V18_TARGETS_READY" or
            target_summary["source_hashes"]["lock"] != sha(TARGET_LOCK) or
            config["lambda_rho"] != parent["config"]["lambda_rho"] or
            config["lambda_pi"] != parent["config"]["lambda_pi"] or
            config["epochs"] != parent["config"]["epochs"]):
        raise ValueError("corrected training protocol differs")
    raw, centers, _, _, projector, _, _, _ = arrays("ieee118_acpf")
    jobs = []
    for seed in config["seeds"]:
        physical = make_mode("physical_corrected", seed, raw, projector)
        random = make_mode("random_corrected", seed, raw, projector)
        parent_job, = (row for row in parent["jobs"] if row["seed"] == seed)
        if (state_sha(physical.backbone.state_dict()) != parent_job["initial_backbone_sha256"] or
                state_sha(random.backbone.state_dict()) != parent_job["initial_backbone_sha256"] or
                not all(torch.equal(a, b) for a, b in zip(physical.modulator.parameters(),
                                                          random.modulator.parameters()))):
            raise ValueError("corrected adapter initialization differs")
        target_hashes = {}
        for mode in config["modes"]:
            file = target_path(mode, seed)
            with np.load(file, allow_pickle=False) as saved:
                expected_p = (projector if mode == "physical_corrected" else
                              generic_projector(projector, "ieee118_acpf", seed))
                if (not np.array_equal(saved["centers"], centers) or
                        not np.allclose(saved["projector"], expected_p, atol=1e-10)):
                    raise ValueError(f"corrected targets/projector differ: {mode}/{seed}")
            target_hashes[mode] = sha(file)
        jobs.append({"seed": seed, "target_hashes": target_hashes,
                     "initial_backbone_sha256": parent_job["initial_backbone_sha256"],
                     "adapter_parameters": parent_job["adapter_parameters"]})
    manifest = copy.deepcopy(parent)
    manifest["status"] = STATUS
    manifest["config"]["modes"] = config["modes"]
    manifest["config"]["scope"] = config["scope"]
    manifest["v18_config_sha256"] = sha(CONFIG)
    manifest["parent_v3_sha256"] = sha(PARENT)
    manifest["target_lock_sha256"] = sha(TARGET_LOCK)
    manifest["target_summary_sha256"] = sha(TARGETS / "summary.json")
    manifest["v18_wrapper_sha256"] = sha(Path(__file__))
    manifest["v18_jobs"] = jobs
    manifest["test_or_holdout_used_for_selection"] = False
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

def train(path, output, mode, seed, device):
    manifest = json.loads(path.read_text())
    if (manifest["status"] != STATUS or mode not in manifest["config"]["modes"] or
            manifest["v18_config_sha256"] != sha(CONFIG) or
            manifest["parent_v3_sha256"] != sha(PARENT) or
            manifest["target_lock_sha256"] != sha(TARGET_LOCK) or
            manifest["target_summary_sha256"] != sha(TARGETS / "summary.json") or
            manifest["v18_wrapper_sha256"] != sha(Path(__file__))):
        raise ValueError("corrected training lock differs")
    job, = (row for row in manifest["v18_jobs"] if row["seed"] == seed)
    target_file = target_path(mode, seed)
    if job["target_hashes"][mode] != sha(target_file):
        raise ValueError("corrected target file changed")
    original = arrays("ieee118_acpf")
    with np.load(target_file, allow_pickle=False) as saved:
        rho, pi, centers = saved["rho"], saved["pi"], saved["centers"]
    if not np.array_equal(centers, original[1]):
        raise ValueError("corrected target centers differ")
    def training_arrays(system):
        if system != "ieee118_acpf":
            raise ValueError(system)
        return (original[0], centers, rho, pi, *original[4:])
    def training_model(system, current_mode, current_seed, raw, projector):
        if current_mode != mode or current_seed != seed:
            raise ValueError("unregistered corrected job")
        return make_mode(current_mode, current_seed, raw, projector)
    trainer.CONFIG = PARENT_CONFIG
    trainer.INDICES = INDICES
    trainer.system_arrays = training_arrays
    trainer.make_network = training_model
    return trainer.train(path, output, mode, seed, device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, default=LOCK)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("physical_corrected", "random_corrected"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["v18_jobs"])}, indent=2))
    else:
        if args.out is None or args.mode is None or args.seed is None:
            parser.error("--out, --mode, --seed required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.mode, args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse")}, indent=2))

if __name__ == "__main__":
    main()
