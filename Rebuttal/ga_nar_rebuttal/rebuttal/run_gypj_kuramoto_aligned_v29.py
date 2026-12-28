"""Train all Kuramoto DeepONet banks with valid input-aligned random targets."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal import run_e06_joint_operator as trainer
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.build_gypj_kuramoto_aligned_targets_v29 import (
    CONFIG, OUTPUT as RANDOM_ROOT, SOURCE as PHYSICAL_ROOT,
)

ORIGINAL_FACTORY = trainer.make_network
PARENT = ROOT / "configs/gypj_e06_joint_operator_locked_v1.json"
TARGET_SUMMARY = RANDOM_ROOT / "summary.json"
TARGET_AUDIT = ROOT / "audits/gypj_kuramoto_aligned_v29_target_verification.json"
ORIGINAL = ROOT / "rebuttal_runs/E06_GYPJ_JOINT_OPERATOR_V1/kuramoto64/original"
COHORT_LOCK = ROOT / "configs/gypj_e06_kuramoto_aligned_cohort_locked_v29.json"
STATUS = "LOCKED_GYPJ_KURAMOTO_DEEPONET_ALIGNED_BANK_V29"


def manifest_path(bank):
    return ROOT / f"configs/gypj_e06_kuramoto_aligned_bank{bank}_locked_v29.json"


def target_path(bank, mode):
    if mode == "physics":
        return PHYSICAL_ROOT / "kuramoto64" / str(bank) / "targets.npz"
    if mode == "generic":
        return RANDOM_ROOT / str(bank) / "targets.npz"
    raise ValueError(mode)


def target_arrays(bank, mode):
    with np.load(target_path(bank, mode), allow_pickle=False) as saved:
        return tuple(saved[key].copy() for key in
                     ("center_indices", "centers", "rho", "pi", "projector"))


def model(mode, seed, raw, projector):
    return ORIGINAL_FACTORY("kuramoto64", "physics", seed, raw, projector)


def prepare():
    if COHORT_LOCK.exists() or any(manifest_path(bank).exists() for bank in (101, 202, 303)):
        raise FileExistsError("Kuramoto aligned cohort already locked")
    cfg, parent, targets, audit = [json.loads(path.read_text()) for path in
                                   (CONFIG, PARENT, TARGET_SUMMARY, TARGET_AUDIT)]
    if (cfg["status"] != "PRESPECIFIED_GYPJ_KURAMOTO_ALIGNED_RANDOM_ALL_THREE_BANKS_V29" or
            cfg["bank_seeds"] != [101, 202, 303] or cfg["train_seeds"] != [0, 1, 2] or
            cfg["test_or_holdout_used_for_selection"] or not cfg["all_banks_reported"] or
            parent["status"] != "LOCKED_E06_JOINT_SAME_BACKBONE_OPERATOR_MATRIX" or
            cfg["epochs"] != parent["epochs"]["kuramoto64"] or
            cfg["lambda_rho"] != parent["lambda_rho"] or
            cfg["lambda_pi"] != parent["lambda_pi"] or
            cfg["patience"] != parent["patience"] or
            targets["status"] != "PASS_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGETS_READY" or
            audit["status"] != "PASS_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGET_REPLAY" or
            audit["source_hashes"]["target_summary"] != sha(TARGET_SUMMARY)):
        raise ValueError("Kuramoto aligned training source/protocol differs")
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if parent["source_hashes"]["kuramoto64:dataset"] != sha(dataset):
        raise ValueError("Kuramoto dataset changed")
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
            raise ValueError(f"Kuramoto target alignment/rank differs: {bank}")
        jobs = []
        for seed in cfg["train_seeds"]:
            parent_job, = (row for row in parent["jobs"] if row["system"] == "kuramoto64"
                           and row["seed"] == seed)
            original_metrics = json.loads((ORIGINAL / str(seed) / "metrics.json").read_text())
            if (original_metrics["manifest_sha256"] != sha(PARENT) or
                    original_metrics["checkpoint_sha256"] != sha(ORIGINAL / str(seed) / "checkpoint.pt") or
                    original_metrics["epochs_completed"] > cfg["epochs"] or
                    original_metrics["initial_backbone_state_sha256"] !=
                    parent_job["initial_backbone_state_sha256"]):
                raise ValueError(f"Kuramoto original checkpoint differs: {seed}")
            physical = model("physics", seed, raw, true_projector)
            generic = model("generic", seed, raw, random_projector)
            if (state_sha(physical.backbone.state_dict()) != parent_job["initial_backbone_state_sha256"] or
                    state_sha(generic.backbone.state_dict()) != parent_job["initial_backbone_state_sha256"] or
                    not all(torch.equal(a, b) for a, b in zip(
                        physical.modulator.parameters(), generic.modulator.parameters())) or
                    sum(p.numel() for p in physical.modulator.parameters()) !=
                    parent_job["adapter_trainable_parameters"]):
                raise ValueError(f"Kuramoto adapter initialization/capacity differs: {bank}/{seed}")
            jobs.append({"seed": seed,
                         "initial_backbone_sha256": parent_job["initial_backbone_state_sha256"],
                         "adapter_parameters": parent_job["adapter_trainable_parameters"],
                         "original_checkpoint_sha256": original_metrics["checkpoint_sha256"]})
        manifest = copy.deepcopy(parent)
        manifest["status"] = STATUS
        manifest["scope"] = cfg["scope"] + f" Bank={bank}."
        manifest["source_hashes"]["kuramoto64:geometry"] = sha(TARGET_SUMMARY)
        manifest["v29_config_sha256"] = sha(CONFIG)
        manifest["v29_parent_sha256"] = sha(PARENT)
        manifest["v29_target_summary_sha256"] = sha(TARGET_SUMMARY)
        manifest["v29_target_audit_sha256"] = sha(TARGET_AUDIT)
        manifest["v29_wrapper_sha256"] = sha(Path(__file__))
        manifest["v29_bank"] = bank
        manifest["v29_targets_sha256"] = {mode: sha(target_path(bank, mode))
                                          for mode in ("physics", "generic")}
        manifest["v29_jobs"] = jobs
        manifest_path(bank).write_text(json.dumps(manifest, indent=2) + "\n")
        records.append({"bank": bank, "rank": rank,
                        "manifest_sha256": sha(manifest_path(bank)),
                        "target_physical_sha256": sha(target_path(bank, "physics")),
                        "target_random_sha256": sha(target_path(bank, "generic"))})
    cohort = {"status": "LOCKED_GYPJ_KURAMOTO_DEEPONET_ALIGNED_ALL_BANKS_V29",
              "config_sha256": sha(CONFIG), "parent_sha256": sha(PARENT),
              "target_summary_sha256": sha(TARGET_SUMMARY),
              "target_audit_sha256": sha(TARGET_AUDIT),
              "runner_sha256": sha(Path(__file__)),
              "bank_records": records,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    COHORT_LOCK.write_text(json.dumps(cohort, indent=2) + "\n")
    return cohort


def train(bank, mode, seed, output, device):
    manifest = json.loads(manifest_path(bank).read_text())
    if (manifest["status"] != STATUS or manifest["v29_bank"] != bank or
            manifest["v29_config_sha256"] != sha(CONFIG) or
            manifest["v29_parent_sha256"] != sha(PARENT) or
            manifest["v29_target_summary_sha256"] != sha(TARGET_SUMMARY) or
            manifest["v29_target_audit_sha256"] != sha(TARGET_AUDIT) or
            manifest["v29_wrapper_sha256"] != sha(Path(__file__)) or
            manifest["v29_targets_sha256"][mode] != sha(target_path(bank, mode))):
        raise ValueError("Kuramoto aligned training lock differs")
    original = system_arrays("kuramoto64")
    ids, centers, rho, pi, projector = target_arrays(bank, mode)

    def training_arrays(system):
        if system != "kuramoto64":
            raise ValueError(system)
        return original[0], centers, rho, pi, projector, original[5], TARGET_SUMMARY, None

    def training_network(system, current_mode, current_seed, raw, current_projector):
        if (system, current_mode, current_seed) != ("kuramoto64", mode, seed):
            raise ValueError("unregistered Kuramoto aligned job")
        return model(mode, seed, raw, current_projector)

    original_arrays = trainer.system_arrays
    original_network = trainer.make_network
    original_shuffle = trainer.shuffle_order
    trainer.system_arrays = training_arrays
    trainer.make_network = training_network
    trainer.shuffle_order = lambda system, seed, count: np.arange(count)
    try:
        return trainer.train(manifest_path(bank), output / str(bank),
                             "kuramoto64", mode, seed, device)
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
