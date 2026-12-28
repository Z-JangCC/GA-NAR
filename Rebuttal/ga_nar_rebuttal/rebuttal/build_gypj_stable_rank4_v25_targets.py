"""Exact-trace targets under an independently estimated stable rank-4 projector."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_e06_same_backbone import generic_projector
from rebuttal.run_lrkz_q2_exact_trace_holdout import score_center

CONFIG = ROOT / "configs/gypj_e06_ieee_stable_rank4_v25.json"
LOCK = ROOT / "configs/gypj_e06_ieee_stable_rank4_target_locked_v25.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_STABLE_RANK4_TARGETS_V25"
SOURCE_SUMMARY = ROOT / "rebuttal_runs/ABOK_V21_IEEE_INDEPENDENT_GATE/summary.json"
SOURCE_GLOBAL = ROOT / "rebuttal_runs/ABOK_V21_IEEE_INDEPENDENT_GATE/global_bank.npz"
SOURCE_VERIFICATION = ROOT / "audits/abok_v21_ieee_independent_gate_verification.json"
SOURCE_CONTRACT_AUDIT = ROOT / "audits/gypj_v24_revised_gate_contract.json"
EXACT_RANK5 = ROOT / "rebuttal_runs/E04J_IEEE_EXACT_TARGETS_V8/geometry_targets.npz"
STATUS = "LOCKED_GYPJ_IEEE_STABLE_RANK4_EXACT_TARGETS_V25"


def projector_from_source():
    with np.load(SOURCE_GLOBAL, allow_pickle=False) as saved:
        scores = saved["raw_scores"].mean(axis=-1)
        directions = saved["directions"]
        source_indices = saved["center_indices"].astype(int)
        if (scores.shape != (1024, 1024) or directions.shape != (1024, 1024, 99) or
                not saved["valid"].all()):
            raise ValueError("stable-projector source bank differs")
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / len(scores)
    projector, rank, _ = extract_dominant_response_subspace(
        project_response_operator(moment)[0], mass=.8)
    if rank != 4 or abs(float(np.trace(projector)) - 4) > 1e-8:
        raise ValueError("stable-projector source rank differs")
    return projector, source_indices


def projector_for(slot, physical):
    return physical if slot == "physical" else generic_projector(physical, "ieee118_acpf", int(slot))


def directions_for(projector):
    values, vectors = np.linalg.eigh(projector)
    dominant, complement = vectors[:, values > .5], vectors[:, values <= .5]
    if dominant.shape != (99, 4) or complement.shape != (99, 95):
        raise ValueError("rank-4 basis differs")
    return np.concatenate((dominant.T, complement.T))


def prepare():
    if LOCK.exists() or OUTPUT.exists():
        raise FileExistsError("rank-4 target lock or output exists")
    config = json.loads(CONFIG.read_text())
    source_summary = json.loads(SOURCE_SUMMARY.read_text())
    source_verification = json.loads(SOURCE_VERIFICATION.read_text())
    contract_audit = json.loads(SOURCE_CONTRACT_AUDIT.read_text())
    raw, centers, _, _, _, dataset, _, _ = system_arrays("ieee118_acpf")
    if (config["status"] != "PRESPECIFIED_GYPJ_STABLE_PROJECTOR_EXACT_TARGET_TEST_AFTER_V24_AUDIT" or
            config["projector_rank"] != 4 or config["rank_mass_rule"] != .8 or
            config["holdout_used_for_selection"] or
            source_summary["status"] != "V21_REVISED_GATE_PASS" or
            source_summary["source_hashes"]["global_bank"] != sha(SOURCE_GLOBAL) or
            source_verification["status"] != "PASS_V21_INDEPENDENT_PHYSICAL_GATE_REPLAY" or
            contract_audit["status"] != "CONFIRMED_GYPJ_REVISED_GATE_RHO_SOURCE_AND_AB_SPLIT_MISMATCH"):
        raise ValueError("rank-4 target source/protocol differs")
    physical, source_indices = projector_from_source()
    with np.load(EXACT_RANK5, allow_pickle=False) as saved:
        target_ids = saved["center_indices"].astype(int)
        if (not np.array_equal(saved["centers"], centers) or
                np.intersect1d(source_indices, target_ids).size or
                not np.isin(target_ids, raw["train"]).all()):
            raise ValueError("rank-4 target centers/source split differ")
        rank5_projector = saved["projector"]
    overlap_rank5 = float(np.trace(physical @ rank5_projector) / 4)
    OUTPUT.mkdir(parents=True)
    projector_file = OUTPUT / "physical_projector.npz"
    np.savez_compressed(projector_file, projector=physical,
                        source_center_indices=source_indices)
    lock = {"status": STATUS, "config": config,
            "source_hashes": {"config": sha(CONFIG), "source_summary": sha(SOURCE_SUMMARY),
                              "source_global": sha(SOURCE_GLOBAL),
                              "source_verification": sha(SOURCE_VERIFICATION),
                              "source_contract_audit": sha(SOURCE_CONTRACT_AUDIT),
                              "exact_rank5_targets": sha(EXACT_RANK5),
                              "dataset": sha(dataset), "builder": sha(Path(__file__)),
                              "physical_projector": sha(projector_file)},
            "rank": 4, "projector_overlap_with_old_rank5": overlap_rank5,
            "source_and_target_centers_disjoint": True,
            "test_or_holdout_used_for_selection": False,
            "submitted_appendix_j_certified": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def source():
    lock = json.loads(LOCK.read_text())
    raw, centers, _, _, _, dataset, _, _ = system_arrays("ieee118_acpf")
    files = {"config": CONFIG, "source_summary": SOURCE_SUMMARY,
             "source_global": SOURCE_GLOBAL, "source_verification": SOURCE_VERIFICATION,
             "source_contract_audit": SOURCE_CONTRACT_AUDIT,
             "exact_rank5_targets": EXACT_RANK5, "dataset": dataset,
             "builder": Path(__file__),
             "physical_projector": OUTPUT / "physical_projector.npz"}
    if (lock["status"] != STATUS or
            any(lock["source_hashes"][key] != sha(file) for key, file in files.items())):
        raise ValueError("rank-4 target source changed after lock")
    with np.load(OUTPUT / "physical_projector.npz", allow_pickle=False) as saved:
        physical = saved["projector"].copy()
        source_ids = saved["source_center_indices"].astype(int)
    with np.load(EXACT_RANK5, allow_pickle=False) as saved:
        target_ids = saved["center_indices"].astype(int)
        rho = saved["rho"].copy()
        normalizer = float(saved["rho_normalizer"])
    if (not np.array_equal(centers, raw["q"][target_ids]) or
            np.intersect1d(source_ids, target_ids).size):
        raise ValueError("rank-4 source/target center contract changed")
    return lock, raw, centers, target_ids, rho, normalizer, physical


def build(slot):
    if slot not in ("physical", "0", "1", "2"):
        raise ValueError(slot)
    file = OUTPUT / slot / "targets.npz"
    if file.exists():
        raise FileExistsError(file)
    lock, raw, centers, ids, rho, normalizer, physical = source()
    projector = projector_for(slot, physical)
    directions = directions_for(projector)
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    states = np.empty((len(ids), 181), dtype=np.float64)
    states[:, retained] = raw["z"][ids]
    states[:, removed] = raw["fixed_output_values"]
    tasks = [(i, centers[i], states[i], raw["q_scale"], raw["z_scale"],
              retained, directions) for i in range(len(ids))]
    scores = np.full((len(ids), 99), np.nan)
    residuals = np.full(len(ids), np.nan)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=lock["config"]["workers_per_bank"]) as pool:
        futures = [pool.submit(score_center, task) for task in tasks]
        for future in as_completed(futures):
            index, values, residual = future.result()
            scores[index], residuals[index] = values, residual
    wall = time.perf_counter() - started
    if (not np.isfinite(scores).all() or np.any(scores < 0) or
            float(residuals.max()) > 1e-8):
        raise ValueError("rank-4 exact response bank invalid")
    total = scores.sum(axis=1)
    pi = np.stack((scores[:, :4].sum(axis=1) / total,
                   scores[:, 4:].sum(axis=1) / total), axis=1)
    with np.load(EXACT_RANK5, allow_pickle=False) as saved:
        reference_total = normalizer * saved["rho"] / (1 - saved["rho"])
    trace_error = float(np.max(np.abs(total - reference_total) /
                               (np.abs(reference_total) + 1e-12)))
    if trace_error > 1e-6:
        raise ValueError(f"rank-4 total trace differs: {trace_error}")
    file.parent.mkdir(parents=True)
    np.savez_compressed(file, centers=centers, center_indices=ids,
                        rho=rho, pi=pi, projector=projector,
                        directional_frobenius_scores=scores,
                        center_residuals=residuals, total_response=total)
    report = {"status": "GYPJ_IEEE_STABLE_RANK4_V25_TARGET_BANK_READY",
              "slot": slot, "centers": len(ids), "rank": 4,
              "response_calls": len(ids) * 99,
              "max_center_residual": float(residuals.max()),
              "max_relative_total_trace_error": trace_error,
              "rho_mean": float(rho.mean()),
              "pi_dominant_mean": float(pi[:, 0].mean()),
              "pi_dominant_sample_sd": float(np.std(pi[:, 0], ddof=1)),
              "wall_sec": wall, "test_data_used": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "targets": sha(file),
                                "builder": sha(Path(__file__))}}
    (file.parent / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def finalize():
    source()
    rows = []
    for slot in ("physical", "0", "1", "2"):
        folder = OUTPUT / slot
        report = json.loads((folder / "summary.json").read_text())
        if (report["status"] != "GYPJ_IEEE_STABLE_RANK4_V25_TARGET_BANK_READY" or
                report["source_hashes"]["lock"] != sha(LOCK) or
                report["source_hashes"]["targets"] != sha(folder / "targets.npz")):
            raise ValueError(f"rank-4 target bank incomplete: {slot}")
        rows.append(report)
    summary = {"status": "PASS_GYPJ_IEEE_STABLE_RANK4_V25_TARGETS_READY",
               "rows": rows, "banks": 4,
               "response_calls_per_bank": 101376,
               "test_or_holdout_used_for_selection": False,
               "submitted_appendix_j_certified": False,
               "source_hashes": {"lock": sha(LOCK), "builder": sha(Path(__file__))}}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--slot", choices=("physical", "0", "1", "2"))
    args = parser.parse_args()
    if args.prepare:
        result = prepare()
    elif args.finalize:
        result = finalize()
    elif args.slot is not None:
        result = build(args.slot)
    else:
        parser.error("choose --prepare, --slot, or --finalize")
    print(json.dumps({key: result[key] for key in
                      ("status", "slot", "banks", "response_calls",
                       "max_relative_total_trace_error") if key in result}, indent=2))


if __name__ == "__main__":
    main()
