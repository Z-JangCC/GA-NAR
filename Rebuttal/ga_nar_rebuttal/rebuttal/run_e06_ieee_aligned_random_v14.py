"""Train same-DeepONet random-projector adapters with aligned response targets."""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import numpy as np
from rebuttal import run_e06_ieee_lowlabel as trainer
from rebuttal.run_e06_joint_operator import ROOT, make_network as model_factory, sha, system_arrays as source_arrays
from rebuttal.run_e06_same_backbone import generic_projector

PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
CONFIG = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_v3.json"
INDICES = ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
TARGETS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_TARGETS_V14"
TARGET_LOCK = ROOT / "configs/gypj_e06_ieee_aligned_random_locked_v14.json"
LOCK = ROOT / "configs/gypj_e06_ieee_aligned_random_training_locked_v14.json"
PRIOR_TRAIN = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_CENTERS_V3"
STATUS = "LOCKED_E06_IEEE_ALIGNED_RANDOM_TRAINING_V14"

def prepare(path):
    if path.exists():
        raise FileExistsError(path)
    parent = json.loads(PARENT.read_text())
    target_summary_path = TARGETS / "summary.json"
    target_summary = json.loads(target_summary_path.read_text())
    if (parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            target_summary["status"] != "E06_IEEE_ALIGNED_RANDOM_TARGETS_READY_UNEVALUATED" or
            target_summary["source_hashes"]["lock"] != sha(TARGET_LOCK)):
        raise ValueError("parent/target protocol differs")
    manifest = copy.deepcopy(parent)
    manifest["status"] = STATUS
    manifest["config"]["modes"] = ["aligned_random"]
    manifest["config"]["scope"] = (
        "Exact-capacity random projector with corresponding physical response descriptors; "
        "paired with V3 original/physical DeepONet checkpoints on a new holdout.")
    manifest["parent_v3_manifest_sha256"] = sha(PARENT)
    manifest["target_lock_sha256"] = sha(TARGET_LOCK)
    manifest["target_summary_sha256"] = sha(target_summary_path)
    manifest["wrapper_sha256"] = sha(Path(__file__))
    manifest["physical_jobs"] = []
    manifest["aligned_random_targets"] = []
    for seed in manifest["config"]["seeds"]:
        row, = (item for item in target_summary["rows"] if item["seed"] == seed)
        target_file = TARGETS / str(seed) / "targets.npz"
        if (row["targets_sha256"] != sha(target_file) or
                row["physical_response_calls"] != 8192):
            raise ValueError(f"random response budget differs: {seed}")
        with np.load(target_file, allow_pickle=False) as saved:
            if (saved["centers"].shape != (1024, 99) or
                    saved["rho"].shape != (1024,) or
                    saved["pi"].shape != (1024, 2)):
                raise ValueError("random target shape differs")
        original = PRIOR_TRAIN / "original" / str(seed) / "checkpoint.pt"
        physical = PRIOR_TRAIN / "physics" / str(seed) / "checkpoint.pt"
        manifest["physical_jobs"].append({"seed": seed, "original_checkpoint_sha256": sha(original),
                                          "physical_checkpoint_sha256": sha(physical)})
        manifest["aligned_random_targets"].append({"seed": seed, "sha256": sha(target_file),
                                                    "physical_response_calls": 8192,
                                                    "nominal_rhs_actions": 16777216})
    manifest["test_or_holdout_used_for_selection"] = False
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest

def train(path, output, seed, device):
    manifest = json.loads(path.read_text())
    target_file = TARGETS / str(seed) / "targets.npz"
    row, = (item for item in manifest["aligned_random_targets"] if item["seed"] == seed)
    if (manifest["status"] != STATUS or manifest["parent_v3_manifest_sha256"] != sha(PARENT) or
            manifest["target_lock_sha256"] != sha(TARGET_LOCK) or
            manifest["target_summary_sha256"] != sha(TARGETS / "summary.json") or
            manifest["wrapper_sha256"] != sha(Path(__file__)) or
            row["sha256"] != sha(target_file)):
        raise ValueError("random control lock changed")
    original = source_arrays("ieee118_acpf")
    with np.load(target_file, allow_pickle=False) as saved:
        centers, rho, pi = saved["centers"], saved["rho"], saved["pi"]
        target_projector = saved["projector"]
    if not np.array_equal(original[1], centers):
        raise ValueError("random targets not aligned with physical centers")
    if not np.allclose(target_projector, generic_projector(original[4], "ieee118_acpf", seed), atol=1e-10):
        raise ValueError("random target projector differs from model projector")
    def aligned_arrays(system):
        if system != "ieee118_acpf":
            raise ValueError(system)
        return (original[0], centers, rho, pi, original[4], *original[5:])
    def random_model(system, mode, current_seed, raw, projector):
        if mode != "aligned_random" or current_seed != seed:
            raise ValueError("unregistered aligned-random job")
        return model_factory(system, "generic", current_seed, raw, projector)
    trainer.CONFIG = CONFIG
    trainer.INDICES = INDICES
    trainer.system_arrays = aligned_arrays
    trainer.make_network = random_model
    return trainer.train(path, output, "aligned_random", seed, device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--manifest", type=Path, default=LOCK)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["aligned_random_targets"])}, indent=2))
    else:
        if args.out is None or args.seed is None:
            parser.error("--out and --seed required")
        result = train(args.manifest.resolve(), args.out.resolve(), args.seed, args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "mode", "seed", "best_validation_mse")}, indent=2))

if __name__ == "__main__":
    main()
