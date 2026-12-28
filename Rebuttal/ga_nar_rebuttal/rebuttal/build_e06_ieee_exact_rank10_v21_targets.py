"""Recompute train-only exact response allocation for rank-10 projectors."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_e06_same_backbone import generic_projector
from rebuttal.run_lrkz_q2_exact_trace_holdout import score_center

CONFIG = ROOT / "configs/gypj_e06_ieee_exact_rank10_v21.json"
LOCK = ROOT / "configs/gypj_e06_ieee_exact_rank10_target_locked_v21.json"
EXACT_RANK5 = ROOT / "rebuttal_runs/E04J_IEEE_EXACT_TARGETS_V8/geometry_targets.npz"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
RANK_AUDIT = ROOT / "audits/gypj_ieee_projector_rank_contract_v18.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_EXACT_RANK10_TARGETS_V21"
STATUS = "LOCKED_GYPJ_IEEE_EXACT_RANK10_TARGETS_V21"


def projector_for(slot, physical):
    return physical if slot == "physical" else generic_projector(physical, "ieee118_acpf", int(slot))


def basis_directions(projector):
    values, vectors = np.linalg.eigh(projector)
    dominant = vectors[:, values > .5]
    complement = vectors[:, values <= .5]
    if (dominant.shape != (99, 10) or complement.shape != (99, 89) or
            not np.allclose(projector @ projector, projector, atol=1e-10)):
        raise ValueError("rank-10 projector basis differs")
    return np.concatenate((dominant.T, complement.T))


def prepare():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    config = json.loads(CONFIG.read_text())
    parent = json.loads(PARENT.read_text())
    rank_audit = json.loads(RANK_AUDIT.read_text())
    raw, centers, _, _, physical, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (config["status"] != "PRESPECIFIED_RANK_ESTIMATOR_DISCRIMINATION_AFTER_V19" or
            config["projector_rank"] != 10 or config["rank_mass_rule"] != .9 or
            config["geometry_centers"] != 1024 or config["workers_per_bank"] != 16 or
            config["holdout_used_for_selection"] or
            parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            rank_audit["actual_projector_rank"] != 10 or
            abs(float(np.trace(physical)) - 10) > 1e-8):
        raise ValueError("rank-10 exact-target source differs")
    with np.load(EXACT_RANK5, allow_pickle=False) as saved:
        if not np.array_equal(saved["centers"], centers):
            raise ValueError("rank-5 exact centers differ")
    projectors = {slot: projector_for(slot, physical) for slot in ("physical", "0", "1", "2")}
    for projector in projectors.values():
        basis_directions(projector)
    lock = {"status": STATUS, "config": config,
            "source_hashes": {"config": sha(CONFIG), "parent": sha(PARENT),
                              "dataset": sha(dataset), "geometry": sha(geometry),
                              "exact_rank5": sha(EXACT_RANK5), "rank_audit": sha(RANK_AUDIT),
                              "builder": sha(Path(__file__))},
            "projector_traces": {slot: float(np.trace(projector)) for slot, projector in projectors.items()},
            "test_or_holdout_used_for_selection": False,
            "submitted_appendix_j_certified": False}
    LOCK.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def source():
    lock = json.loads(LOCK.read_text())
    raw, centers, _, _, physical, dataset, geometry, _ = system_arrays("ieee118_acpf")
    paths = {"config": CONFIG, "parent": PARENT, "dataset": dataset,
             "geometry": geometry, "exact_rank5": EXACT_RANK5,
             "rank_audit": RANK_AUDIT, "builder": Path(__file__)}
    if (lock["status"] != STATUS or
            any(lock["source_hashes"][key] != sha(file) for key, file in paths.items())):
        raise ValueError("rank-10 exact-target lock/source changed")
    with np.load(EXACT_RANK5, allow_pickle=False) as saved:
        center_indices = saved["center_indices"].astype(int)
        rho = saved["rho"].copy()
        physical_total_normalizer = float(saved["rho_normalizer"])
    if (not np.isin(center_indices, raw["train"]).all() or
            not np.array_equal(centers, raw["q"][center_indices])):
        raise ValueError("rank-10 exact centers are not train-only")
    return lock, raw, centers, center_indices, rho, physical_total_normalizer, physical


def build(slot):
    if slot not in ("physical", "0", "1", "2"):
        raise ValueError(slot)
    file = OUTPUT / slot / "targets.npz"
    if file.exists():
        raise FileExistsError(file)
    lock, raw, centers, indices, rho, normalizer, physical = source()
    projector = projector_for(slot, physical)
    directions = basis_directions(projector)
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    states = np.empty((len(indices), 181), dtype=np.float64)
    states[:, retained] = raw["z"][indices]
    states[:, removed] = raw["fixed_output_values"]
    tasks = [(i, centers[i], states[i], raw["q_scale"], raw["z_scale"],
              retained, directions) for i in range(len(indices))]
    scores = np.full((len(indices), 99), np.nan)
    residuals = np.full(len(indices), np.nan)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=lock["config"]["workers_per_bank"]) as pool:
        futures = [pool.submit(score_center, task) for task in tasks]
        for future in as_completed(futures):
            index, values, residual = future.result()
            scores[index], residuals[index] = values, residual
    wall = time.perf_counter() - start
    if (not np.isfinite(scores).all() or np.any(scores < 0) or
            float(residuals.max()) > 1e-8):
        raise ValueError("rank-10 physical response bank invalid")
    total = scores.sum(axis=1)
    pi = np.stack((scores[:, :10].sum(axis=1) / total,
                   scores[:, 10:].sum(axis=1) / total), axis=1)
    with np.load(EXACT_RANK5, allow_pickle=False) as saved:
        old_total = normalizer * saved["rho"] / (1 - saved["rho"])
    relative_trace_error = float(np.max(np.abs(total - old_total) / (np.abs(old_total) + 1e-12)))
    if relative_trace_error > 1e-6:
        raise ValueError(f"exact total trace differs by projector: {relative_trace_error}")
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, centers=centers, center_indices=indices,
                        rho=rho, pi=pi, projector=projector,
                        directional_frobenius_scores=scores,
                        center_residuals=residuals, total_response=total)
    report = {"status": "GYPJ_IEEE_EXACT_RANK10_V21_TARGET_BANK_READY",
              "slot": slot, "centers": len(indices), "rank": 10,
              "response_calls": len(indices) * 99,
              "max_center_residual": float(residuals.max()),
              "max_relative_total_trace_error_vs_rank5": relative_trace_error,
              "rho_mean": float(rho.mean()), "pi_dominant_mean": float(pi[:, 0].mean()),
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
        if (report["status"] != "GYPJ_IEEE_EXACT_RANK10_V21_TARGET_BANK_READY" or
                report["source_hashes"]["lock"] != sha(LOCK) or
                report["source_hashes"]["targets"] != sha(folder / "targets.npz")):
            raise ValueError(f"rank-10 target bank incomplete: {slot}")
        rows.append(report)
    summary = {"status": "PASS_GYPJ_IEEE_EXACT_RANK10_V21_TARGETS_READY",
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
                       "max_relative_total_trace_error_vs_rank5") if key in result}, indent=2))


if __name__ == "__main__":
    main()
