"""Build rho/pi targets consistent with the manuscript's dimension factors."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays

CONFIG = ROOT / "configs/gypj_e06_ieee_dimension_corrected_v18.json"
LOCK = ROOT / "configs/gypj_e06_ieee_dimension_corrected_target_locked_v18.json"
PHYSICAL_BANK = ROOT / "rebuttal_runs/E04J_IEEE_ALLOCATION_HUTCH_V3_1024CENTERS/response_bank.npz"
RANDOM_ROOT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_TARGETS_V14"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
RANK_AUDIT = ROOT / "audits/gypj_ieee_projector_rank_contract_v18.json"

def dimension_corrected_pi(dominant, complement, rank, dimension):
    dominant = np.asarray(dominant, dtype=np.float64)
    complement = np.asarray(complement, dtype=np.float64)
    weighted_dominant = rank * dominant
    weighted_complement = (dimension - rank) * complement
    total = weighted_dominant + weighted_complement
    if np.any(total <= 0) or not np.isfinite(total).all():
        raise ValueError("allocation response mass is invalid")
    return np.stack((weighted_dominant / total, weighted_complement / total), axis=1)

def prepare(path):
    if path.exists():
        raise FileExistsError(path)
    config = json.loads(CONFIG.read_text())
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    rank_audit = json.loads(RANK_AUDIT.read_text())
    if (config["status"] != "PRESPECIFIED_FORMULA_CORRECTION_AFTER_AUDIT" or
            config["input_dimension"] != 99 or config["projector_rank"] != 10 or
            abs(float(np.trace(projector)) - 10) > 1e-8 or
            rank_audit["status"] != "CONFIRMED_GYPJ_IEEE_RANK_AND_ALLOCATION_TARGET_CONTRACT_MISMATCH" or
            rank_audit["actual_projector_rank"] != config["projector_rank"] or
            config["holdout_used_for_selection"]):
        raise ValueError("dimension-corrected protocol differs")
    report = {"status": "LOCKED_E06_IEEE_DIMENSION_CORRECTED_TARGETS_V18",
              "config": config,
              "source_hashes": {"config": sha(CONFIG), "parent": sha(PARENT),
                                "dataset": sha(dataset), "geometry": sha(geometry),
                                "physical_bank": sha(PHYSICAL_BANK),
                                "random_summary": sha(RANDOM_ROOT / "summary.json"),
                                "rank_audit": sha(RANK_AUDIT),
                                "builder": sha(Path(__file__))},
              "random_source_hashes": {
                  str(seed): sha(RANDOM_ROOT / str(seed) / "targets.npz")
                  for seed in config["seeds"]},
              "holdout_used_for_selection": False}
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report

def build(path, output):
    if output.exists():
        raise FileExistsError(output)
    lock = json.loads(path.read_text())
    config = lock["config"]
    if (lock["status"] != "LOCKED_E06_IEEE_DIMENSION_CORRECTED_TARGETS_V18" or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["physical_bank"] != sha(PHYSICAL_BANK) or
            lock["source_hashes"]["random_summary"] != sha(RANDOM_ROOT / "summary.json") or
            lock["source_hashes"]["builder"] != sha(Path(__file__)) or
            lock["source_hashes"]["rank_audit"] != sha(RANK_AUDIT)):
        raise ValueError("formula-correction source changed")
    raw, centers, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if lock["source_hashes"]["dataset"] != sha(dataset) or lock["source_hashes"]["geometry"] != sha(geometry):
        raise ValueError("physical training source changed")
    with np.load(PHYSICAL_BANK, allow_pickle=False) as saved:
        responses = saved["raw_allocation"]
        bank_centers = saved["centers"]
        center_indices = saved["center_indices"]
    if responses.shape != (1024, 8, 1024) or not np.array_equal(centers, bank_centers):
        raise ValueError("physical bank/center alignment differs")
    rank, dimension = config["projector_rank"], config["input_dimension"]
    dominant = responses[:, :4].mean(axis=(1, 2))
    complement = responses[:, 4:].mean(axis=(1, 2))
    weighted_dominant = rank * dominant
    weighted_complement = (dimension - rank) * complement
    weighted_total = weighted_dominant + weighted_complement
    normalizer = float(weighted_total.mean())
    shared_rho = weighted_total / (weighted_total + normalizer)
    physical_pi = dimension_corrected_pi(dominant, complement, rank, dimension)
    if not np.isfinite(shared_rho).all() or not np.isfinite(physical_pi).all():
        raise ValueError("corrected physical targets nonfinite")
    if abs(float(np.trace(projector)) - rank) > 1e-8:
        raise ValueError("target weighting rank differs from actual projector")
    output.mkdir(parents=True)
    physical_dir = output / "physical"
    physical_dir.mkdir()
    physical_file = physical_dir / "targets.npz"
    np.savez_compressed(physical_file, centers=centers, center_indices=center_indices,
                        rho=shared_rho, pi=physical_pi, projector=projector,
                        rho_normalizer=normalizer)
    rows = [{"variant": "physical", "seed": None,
             "targets_sha256": sha(physical_file),
             "rho_mean": float(shared_rho.mean()),
             "rho_sample_sd": float(np.std(shared_rho, ddof=1)),
             "pi_dominant_mean": float(physical_pi[:, 0].mean()),
             "pi_dominant_sample_sd": float(np.std(physical_pi[:, 0], ddof=1))}]
    for seed in config["seeds"]:
        old_file = RANDOM_ROOT / str(seed) / "targets.npz"
        if lock["random_source_hashes"][str(seed)] != sha(old_file):
            raise ValueError(f"random source changed: {seed}")
        with np.load(old_file, allow_pickle=False) as saved:
            old_pi, random_projector = saved["pi"], saved["projector"]
            random_centers = saved["centers"]
            random_indices = saved["center_indices"]
        if not np.array_equal(random_centers, centers) or not np.array_equal(random_indices, center_indices):
            raise ValueError(f"random center source differs: {seed}")
        random_pi = dimension_corrected_pi(old_pi[:, 0], old_pi[:, 1], rank, dimension)
        folder = output / "random" / str(seed)
        folder.mkdir(parents=True)
        file = folder / "targets.npz"
        np.savez_compressed(file, centers=centers, center_indices=center_indices,
                            rho=shared_rho, pi=random_pi, projector=random_projector,
                            rho_normalizer=normalizer)
        rows.append({"variant": "random", "seed": seed,
                     "targets_sha256": sha(file),
                     "rho_mean": float(shared_rho.mean()),
                     "rho_sample_sd": float(np.std(shared_rho, ddof=1)),
                     "pi_dominant_mean": float(random_pi[:, 0].mean()),
                     "pi_dominant_sample_sd": float(np.std(random_pi[:, 0], ddof=1))})
    report = {"status": "E06_IEEE_DIMENSION_CORRECTED_V18_TARGETS_READY",
              "rows": rows, "physical_response_calls": 8192,
              "random_response_calls_per_seed": 8192,
              "rho_source_rule": "shared dimension-weighted total from physical bank; same rho targets for both projectors",
              "actual_projector_rank": rank,
              "source_rank5_gate_valid_for_this_projector": False,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(path), "physical_bank": sha(PHYSICAL_BANK),
                                "builder": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = prepare(args.lock.resolve()) if args.prepare else build(args.lock.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "rows": result.get("rows")}, indent=2))

if __name__ == "__main__":
    main()
