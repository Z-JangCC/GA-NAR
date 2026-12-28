"""Train all three Heat FNO banks with input-aligned physical/random targets."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal import run_e06_joint_operator as trainer
from rebuttal.run_e06_joint_operator import ROOT, SOURCE, sha, state_sha, system_arrays

ORIGINAL_FACTORY = trainer.make_network

CONFIG = ROOT / "configs/gypj_e06_heat_aligned_v27.json"
PARENT = ROOT / "configs/gypj_e06_joint_operator_locked_v1.json"
TARGET_SUMMARY = ROOT / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1/summary.json"
TARGET_AUDIT = ROOT / "audits/abok_q2_heat_attribution_verification.json"
TARGET_ROOT = ROOT / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1"
ORIGINAL = ROOT / "rebuttal_runs/E06_GYPJ_JOINT_OPERATOR_V1/nonlinear_heat_fem/original"
COHORT_LOCK = ROOT / "configs/gypj_e06_heat_aligned_cohort_locked_v27.json"
STATUS = "LOCKED_GYPJ_HEAT_FNO_ALIGNED_RANDOM_BANK_V27"


def manifest_path(bank):
    return ROOT / f"configs/gypj_e06_heat_aligned_bank{bank}_locked_v27.json"


def target_path(bank, mode):
    variant = "physics_true" if mode == "physics" else "projector_random"
    return TARGET_ROOT / str(bank) / variant / "targets.npz"


def target_arrays(bank, mode):
    with np.load(target_path(bank, mode), allow_pickle=False) as saved:
        return tuple(saved[key].copy() for key in
                     ("center_indices", "centers", "rho", "pi", "projector"))


def model(mode, seed, raw, projector):
    return ORIGINAL_FACTORY("nonlinear_heat_fem", "physics", seed, raw, projector)


def prepare():
    if COHORT_LOCK.exists() or any(manifest_path(bank).exists() for bank in (101, 202, 303)):
        raise FileExistsError("Heat aligned cohort already locked")
    cfg, parent, targets, audit = [json.loads(path.read_text()) for path in
                                   (CONFIG, PARENT, TARGET_SUMMARY, TARGET_AUDIT)]
    if (cfg["status"] != "PRESPECIFIED_GYPJ_HEAT_FNO_ALIGNED_RANDOM_ALL_THREE_BANKS_V27" or
            cfg["bank_seeds"] != [101, 202, 303] or cfg["train_seeds"] != [0, 1, 2] or
            cfg["test_or_holdout_used_for_selection"] or not cfg["all_banks_reported"] or
            parent["status"] != "LOCKED_E06_JOINT_SAME_BACKBONE_OPERATOR_MATRIX" or
            cfg["epochs"] != parent["epochs"]["nonlinear_heat_fem"] or
            cfg["lambda_rho"] != parent["lambda_rho"] or
            cfg["lambda_pi"] != parent["lambda_pi"] or
            cfg["patience"] != parent["patience"] or
            targets["status"] != "ABOK_Q2_ATTRIBUTION_TARGETS_COMPLETE" or
            audit["status"] != "PASS_27_MATCHED_ACTIVE_HEAT_ATTRIBUTION_REPLAYS_EXPLORATORY" or
            audit["source_sha256"]["targets"] != sha(TARGET_SUMMARY)):
        raise ValueError("Heat aligned source/protocol differs")
    raw, _, _, _, _, dataset, _, _ = system_arrays("nonlinear_heat_fem")
    if parent["source_hashes"]["nonlinear_heat_fem:dataset"] != sha(dataset):
        raise ValueError("Heat dataset changed")
    records = []
    for bank in cfg["bank_seeds"]:
        true_ids, true_centers, true_rho, true_pi, true_projector = target_arrays(bank, "physics")
        random_ids, random_centers, random_rho, random_pi, random_projector = target_arrays(bank, "generic")
        rank = int(round(float(np.trace(true_projector))))
        if (len(true_ids) != cfg["geometry_centers_per_bank"] or
                not np.array_equal(true_ids, random_ids) or
                not np.array_equal(true_centers, random_centers) or
                not np.array_equal(true_rho, random_rho) or
                not np.array_equal(true_centers, raw["q"][true_ids]) or
                not np.isin(true_ids, raw["train"]).all() or
                np.intersect1d(true_ids, raw["val"]).size or
                np.intersect1d(true_ids, raw["test"]).size or
                abs(float(np.trace(random_projector)) - rank) > 1e-8 or
                not np.allclose(true_pi.sum(axis=1), 1, atol=1e-8) or
                not np.allclose(random_pi.sum(axis=1), 1, atol=1e-8)):
            raise ValueError(f"Heat target alignment/rank differs: {bank}")
        jobs = []
        for seed in cfg["train_seeds"]:
            parent_job, = (row for row in parent["jobs"] if row["system"] == "nonlinear_heat_fem"
                           and row["seed"] == seed)
            original_metrics = json.loads((ORIGINAL / str(seed) / "metrics.json").read_text())
            if (original_metrics["manifest_sha256"] != sha(PARENT) or
                    original_metrics["checkpoint_sha256"] != sha(ORIGINAL / str(seed) / "checkpoint.pt") or
                    original_metrics["epochs_completed"] != cfg["epochs"] or
                    original_metrics["initial_backbone_state_sha256"] !=
                    parent_job["initial_backbone_state_sha256"]):
                raise ValueError(f"Heat original checkpoint differs: {seed}")
            physical = model("physics", seed, raw, true_projector)
            generic = model("generic", seed, raw, random_projector)
            if (state_sha(physical.backbone.state_dict()) != parent_job["initial_backbone_state_sha256"] or
                    state_sha(generic.backbone.state_dict()) != parent_job["initial_backbone_state_sha256"] or
                    not all(torch.equal(a, b) for a, b in zip(
                        physical.modulator.parameters(), generic.modulator.parameters())) or
                    sum(p.numel() for p in physical.modulator.parameters()) !=
                    parent_job["adapter_trainable_parameters"]):
                raise ValueError(f"Heat adapter initialization/capacity differs: {bank}/{seed}")
            jobs.append({"seed": seed,
                         "initial_backbone_sha256": parent_job["initial_backbone_state_sha256"],
                         "adapter_parameters": parent_job["adapter_trainable_parameters"],
                         "original_checkpoint_sha256": original_metrics["checkpoint_sha256"]})
        manifest = copy.deepcopy(parent)
        manifest["status"] = STATUS
        manifest["scope"] = cfg["scope"] + f" Bank={bank}."
        manifest["source_hashes"]["nonlinear_heat_fem:geometry"] = sha(TARGET_SUMMARY)
        manifest["v27_config_sha256"] = sha(CONFIG)
        manifest["v27_parent_sha256"] = sha(PARENT)
        manifest["v27_target_summary_sha256"] = sha(TARGET_SUMMARY)
        manifest["v27_target_audit_sha256"] = sha(TARGET_AUDIT)
        manifest["v27_wrapper_sha256"] = sha(Path(__file__))
        manifest["v27_bank"] = bank
        manifest["v27_targets_sha256"] = {mode: sha(target_path(bank, mode))
                                          for mode in ("physics", "generic")}
        manifest["v27_jobs"] = jobs
        manifest_path(bank).write_text(json.dumps(manifest, indent=2) + "\n")
        records.append({"bank": bank, "rank": rank, "manifest_sha256": sha(manifest_path(bank)),
                        "target_physical_sha256": sha(target_path(bank, "physics")),
                        "target_random_sha256": sha(target_path(bank, "generic"))})
    cohort = {"status": "LOCKED_GYPJ_HEAT_FNO_ALIGNED_ALL_BANKS_V27",
              "config_sha256": sha(CONFIG), "parent_sha256": sha(PARENT),
              "target_summary_sha256": sha(TARGET_SUMMARY),
              "target_audit_sha256": sha(TARGET_AUDIT),
              "runner_sha256": sha(Path(__file__)),
              "bank_records": records, "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    COHORT_LOCK.write_text(json.dumps(cohort, indent=2) + "\n")
    return cohort


def train(bank, mode, seed, output, device):
    manifest = json.loads(manifest_path(bank).read_text())
    if (manifest["status"] != STATUS or manifest["v27_bank"] != bank or
            manifest["v27_config_sha256"] != sha(CONFIG) or
            manifest["v27_parent_sha256"] != sha(PARENT) or
            manifest["v27_target_summary_sha256"] != sha(TARGET_SUMMARY) or
            manifest["v27_target_audit_sha256"] != sha(TARGET_AUDIT) or
            manifest["v27_wrapper_sha256"] != sha(Path(__file__)) or
            manifest["v27_targets_sha256"][mode] != sha(target_path(bank, mode))):
        raise ValueError("Heat aligned training lock differs")
    original = system_arrays("nonlinear_heat_fem")
    ids, centers, rho, pi, projector = target_arrays(bank, mode)

    def training_arrays(system):
        if system != "nonlinear_heat_fem":
            raise ValueError(system)
        return original[0], centers, rho, pi, projector, original[5], TARGET_SUMMARY, None

    def training_network(system, current_mode, current_seed, raw, current_projector):
        if (system, current_mode, current_seed) != ("nonlinear_heat_fem", mode, seed):
            raise ValueError("unregistered Heat aligned job")
        return model(mode, seed, raw, current_projector)

    original_arrays = trainer.system_arrays
    original_network = trainer.make_network
    original_shuffle = trainer.shuffle_order
    trainer.system_arrays = training_arrays
    trainer.make_network = training_network
    trainer.shuffle_order = lambda system, seed, count: np.arange(count)
    try:
        return trainer.train(manifest_path(bank), output / str(bank),
                             "nonlinear_heat_fem", mode, seed, device)
    finally:
        trainer.system_arrays = original_arrays
        trainer.make_network = original_network
        trainer.shuffle_order = original_shuffle


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--bank", type=int, choices=(101, 202, 303))
    parser.add_argument("--mode", choices=("physics", "generic"))
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.prepare:
        result = prepare()
        print(json.dumps({"status": result["status"], "banks": len(result["bank_records"])}, indent=2))
    else:
        if args.bank is None or args.mode is None or args.seed is None or args.out is None:
            parser.error("--bank, --mode, --seed, --out required")
        result = train(args.bank, args.mode, args.seed, args.out.resolve(), args.device)
        print(json.dumps({key: result[key] for key in
                          ("status", "system", "mode", "seed", "best_validation_mse")}, indent=2))


if __name__ == "__main__":
    main()
