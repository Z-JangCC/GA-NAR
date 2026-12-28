"""Train paired DeepONet physical/random geometry with only rho supervision."""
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

CONFIG = ROOT / "configs/gypj_e06_ieee_rho_only_v15.json"
V3 = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
V3_CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
V14 = ROOT / "configs/gypj_e06_ieee_aligned_random_training_locked_v14.json"
TARGETS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_TARGETS_V14"
LOCK = ROOT / "configs/gypj_e06_ieee_rho_only_locked_v15.json"
STATUS = "LOCKED_E06_IEEE_RHO_ONLY_PAIRED_V15"

def make_mode(mode, seed, raw, projector):
    return factory("ieee118_acpf", "physics" if mode == "physical_rho" else "generic",
                   seed, raw, projector)

def prepare(path):
    if path.exists():
        raise FileExistsError(path)
    config, parent, v14 = [json.loads(file.read_text()) for file in (CONFIG, V3, V14)]
    raw, centers, rho, pi, projector, dataset, geometry, _ = arrays("ieee118_acpf")
    if (config["status"] != "PROSPECTIVE_AFTER_V14_RHO_ONLY_DIAGNOSTIC" or
            config["lambda_pi"] != 0 or config["lambda_rho"] != parent["config"]["lambda_rho"] or
            config["epochs"] != parent["config"]["epochs"] or
            v14["status"] != "LOCKED_E06_IEEE_ALIGNED_RANDOM_TRAINING_V14" or
            parent["source_hashes"]["indices"] != sha(INDICES)):
        raise ValueError("rho-only protocol differs from parent")
    jobs = []
    for seed in config["seeds"]:
        target_path = TARGETS / str(seed) / "targets.npz"
        with np.load(target_path, allow_pickle=False) as saved:
            if (not np.array_equal(saved["centers"], centers) or
                    not np.allclose(saved["projector"], generic_projector(projector, "ieee118_acpf", seed))):
                raise ValueError("random rho target projector differs")
        physical = make_mode("physical_rho", seed, raw, projector)
        random = make_mode("random_rho", seed, raw, projector)
        parent_job, = (row for row in parent["jobs"] if row["seed"] == seed)
        if (state_sha(physical.backbone.state_dict()) != parent_job["initial_backbone_sha256"] or
                state_sha(random.backbone.state_dict()) != parent_job["initial_backbone_sha256"] or
                not all(torch.equal(a, b) for a, b in zip(physical.modulator.parameters(),
                                                          random.modulator.parameters()))):
            raise ValueError("paired rho-only initialization differs")
        jobs.append({"seed": seed, "random_targets_sha256": sha(target_path),
                     "backbone_state_sha256": parent_job["initial_backbone_sha256"],
                     "adapter_parameters": parent_job["adapter_parameters"]})
    manifest = copy.deepcopy(parent)
    manifest["status"] = STATUS
    manifest["config"].update({key: config[key] for key in (
        "modes", "epochs", "batch_size", "geometry_batch_size", "patience",
        "learning_rate", "weight_decay", "lr_min", "lambda_rho", "lambda_pi")})
    manifest["config"]["scope"] = config["scope"]
    manifest["source_hashes"]["config"] = sha(V3_CONFIG)
    manifest["v15_config_sha256"] = sha(CONFIG)
    manifest["v3_parent_sha256"] = sha(V3)
    manifest["v14_parent_sha256"] = sha(V14)
    manifest["v14_targets_summary_sha256"] = sha(TARGETS / "summary.json")
    manifest["v15_wrapper_sha256"] = sha(Path(__file__))
    manifest["v15_jobs"] = jobs
    manifest["test_or_holdout_used_for_selection"] = False
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

def train(path, output, mode, seed, device):
    manifest = json.loads(path.read_text())
    job, = (row for row in manifest["v15_jobs"] if row["seed"] == seed)
    target_path = TARGETS / str(seed) / "targets.npz"
    if (manifest["status"] != STATUS or mode not in manifest["config"]["modes"] or
            manifest["v15_config_sha256"] != sha(CONFIG) or
            manifest["v3_parent_sha256"] != sha(V3) or
            manifest["v14_parent_sha256"] != sha(V14) or
            manifest["v14_targets_summary_sha256"] != sha(TARGETS / "summary.json") or
            manifest["v15_wrapper_sha256"] != sha(Path(__file__)) or
            job["random_targets_sha256"] != sha(target_path)):
        raise ValueError("rho-only training lock differs")
    original = arrays("ieee118_acpf")
    with np.load(target_path, allow_pickle=False) as saved:
        random_rho = saved["rho"]
    def training_arrays(system):
        if system != "ieee118_acpf":
            raise ValueError(system)
        if mode == "random_rho":
            return (original[0], original[1], random_rho, original[3], *original[4:])
        return original
    def training_model(system, current_mode, current_seed, raw, projector):
        if current_seed != seed or current_mode != mode:
            raise ValueError("unregistered rho-only job")
        return make_mode(current_mode, current_seed, raw, projector)
    trainer.CONFIG = V3_CONFIG
    trainer.INDICES = INDICES
    trainer.system_arrays = training_arrays
    trainer.make_network = training_model
    return trainer.train(path, output, mode, seed, device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, default=LOCK)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mode", choices=("physical_rho", "random_rho"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["v15_jobs"])}, indent=2))
    else:
        if args.out is None or args.mode is None or args.seed is None:
            parser.error("--out, --mode, --seed required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.mode, args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse")}, indent=2))

if __name__ == "__main__":
    main()
