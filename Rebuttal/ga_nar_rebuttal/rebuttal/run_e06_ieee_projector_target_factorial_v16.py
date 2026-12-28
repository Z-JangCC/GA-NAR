"""Train the two missing cells of a same-DeepONet projector/target factorial."""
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

CONFIG = ROOT / "configs/gypj_e06_ieee_projector_target_factorial_v16.json"
V3 = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
V3_CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
V14 = ROOT / "configs/gypj_e06_ieee_aligned_random_training_locked_v14.json"
TARGETS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_TARGETS_V14"
LOCK = ROOT / "configs/gypj_e06_ieee_projector_target_factorial_locked_v16.json"
STATUS = "LOCKED_E06_IEEE_PROJECTOR_TARGET_FACTORIAL_V16"

def projector_mode(mode):
    return "physics" if mode == "physical_projector_random_targets" else "generic"

def make_mode(mode, seed, raw, projector):
    return factory("ieee118_acpf", projector_mode(mode), seed, raw, projector)

def prepare(path):
    if path.exists():
        raise FileExistsError(path)
    config, parent, v14 = [json.loads(file.read_text()) for file in (CONFIG, V3, V14)]
    raw, centers, _, _, projector, _, _, _ = arrays("ieee118_acpf")
    if (config["status"] != "PROSPECTIVE_AFTER_V14_PROJECTOR_TARGET_FACTORIAL" or
            config["holdout_used_for_selection"] or
            parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            v14["status"] != "LOCKED_E06_IEEE_ALIGNED_RANDOM_TRAINING_V14" or
            config["lambda_rho"] != parent["config"]["lambda_rho"] or
            config["lambda_pi"] != parent["config"]["lambda_pi"]):
        raise ValueError("factorial protocol differs")
    prior_v3 = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_CENTERS_V3"
    prior_v14 = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_V14"
    jobs = []
    for seed in config["seeds"]:
        target_file = TARGETS / str(seed) / "targets.npz"
        with np.load(target_file, allow_pickle=False) as saved:
            if (not np.array_equal(saved["centers"], centers) or
                    not np.allclose(saved["projector"], generic_projector(projector, "ieee118_acpf", seed))):
                raise ValueError("factorial random target source differs")
        a = make_mode("physical_projector_random_targets", seed, raw, projector)
        b = make_mode("random_projector_physical_targets", seed, raw, projector)
        parent_job, = (row for row in parent["jobs"] if row["seed"] == seed)
        if (state_sha(a.backbone.state_dict()) != parent_job["initial_backbone_sha256"] or
                state_sha(b.backbone.state_dict()) != parent_job["initial_backbone_sha256"] or
                not all(torch.equal(x, y) for x, y in zip(a.modulator.parameters(), b.modulator.parameters()))):
            raise ValueError("factorial initialization differs")
        jobs.append({"seed": seed, "random_targets_sha256": sha(target_file),
                     "original_checkpoint_sha256": sha(prior_v3 / "original" / str(seed) / "checkpoint.pt"),
                     "physical_physical_checkpoint_sha256": sha(prior_v3 / "physics" / str(seed) / "checkpoint.pt"),
                     "random_random_checkpoint_sha256": sha(prior_v14 / "aligned_random" / str(seed) / "checkpoint.pt")})
    manifest = copy.deepcopy(parent)
    manifest["status"] = STATUS
    manifest["config"]["modes"] = config["new_modes"]
    manifest["config"]["scope"] = config["scope"]
    manifest["v16_config_sha256"] = sha(CONFIG)
    manifest["v3_parent_sha256"] = sha(V3)
    manifest["v14_parent_sha256"] = sha(V14)
    manifest["v14_targets_summary_sha256"] = sha(TARGETS / "summary.json")
    manifest["v16_wrapper_sha256"] = sha(Path(__file__))
    manifest["v16_jobs"] = jobs
    manifest["test_or_holdout_used_for_selection"] = False
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

def train(path, output, mode, seed, device):
    manifest = json.loads(path.read_text())
    job, = (row for row in manifest["v16_jobs"] if row["seed"] == seed)
    target_file = TARGETS / str(seed) / "targets.npz"
    if (manifest["status"] != STATUS or mode not in manifest["config"]["modes"] or
            manifest["v16_config_sha256"] != sha(CONFIG) or
            manifest["v3_parent_sha256"] != sha(V3) or
            manifest["v14_parent_sha256"] != sha(V14) or
            manifest["v14_targets_summary_sha256"] != sha(TARGETS / "summary.json") or
            manifest["v16_wrapper_sha256"] != sha(Path(__file__)) or
            job["random_targets_sha256"] != sha(target_file)):
        raise ValueError("factorial training lock differs")
    original = arrays("ieee118_acpf")
    with np.load(target_file, allow_pickle=False) as saved:
        random_rho, random_pi = saved["rho"], saved["pi"]
    def training_arrays(system):
        if system != "ieee118_acpf":
            raise ValueError(system)
        if mode == "physical_projector_random_targets":
            return (original[0], original[1], random_rho, random_pi, *original[4:])
        return original
    def training_model(system, current_mode, current_seed, raw, projector):
        if current_seed != seed or current_mode != mode:
            raise ValueError("unregistered factorial job")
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
    parser.add_argument("--mode", choices=("physical_projector_random_targets", "random_projector_physical_targets"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["v16_jobs"])}, indent=2))
    else:
        if args.out is None or args.mode is None or args.seed is None:
            parser.error("--out, --mode, --seed required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.mode, args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse")}, indent=2))

if __name__ == "__main__":
    main()
