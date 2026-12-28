"""Compute real Kuramoto allocation targets under rank-matched random banks."""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.data.geometry import GeometryBanks, build_geometry_banks
from ganar.nrgd.build_geometry import _allocation_chunk
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_e06_same_backbone_kuramoto import random_projector

CONFIG = ROOT / "configs/gypj_e06_kuramoto_aligned_v29.json"
SOURCE = ROOT / "rebuttal_runs/ABOK_Q2_KURAMOTO_MAINSTYLE_TARGETS_V1"
SOURCE_SUMMARY = SOURCE / "summary.json"
SOURCE_AUDIT = ROOT / "audits/abok_q2_kuramoto_mainstyle_verification.json"
LOCK = ROOT / "configs/gypj_e06_kuramoto_aligned_target_locked_v29.json"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_ALIGNED_TARGETS_V29"
STATUS = "LOCKED_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGETS_V29"


def source_target(bank):
    return SOURCE / "kuramoto64" / str(bank) / "targets.npz"


def prepare():
    if LOCK.exists() or OUTPUT.exists():
        raise FileExistsError("Kuramoto aligned target lock/output exists")
    cfg, summary, audit = [json.loads(path.read_text()) for path in
                           (CONFIG, SOURCE_SUMMARY, SOURCE_AUDIT)]
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (cfg["status"] != "PRESPECIFIED_GYPJ_KURAMOTO_ALIGNED_RANDOM_ALL_THREE_BANKS_V29" or
            cfg["bank_seeds"] != [101, 202, 303] or
            cfg["random_target_workers"] != 16 or
            cfg["test_or_holdout_used_for_selection"] or not cfg["all_banks_reported"] or
            summary["status"] != "PASS_THREE_TRAIN_ONLY_KURAMOTO_MAINSTYLE_TARGETS" or
            audit["status"] != "PASS_NINE_KURAMOTO_MAINSTYLE_CHECKPOINT_REPLAYS_EXPLORATORY"):
        raise ValueError("Kuramoto target source/protocol differs")
    locks = []
    for bank in cfg["bank_seeds"]:
        file = source_target(bank)
        manifest = json.loads((file.parent / "manifest.json").read_text())
        with np.load(file, allow_pickle=False) as saved:
            ids, centers, rho, pi, projector = (saved[key] for key in
                                                ("center_indices", "centers", "rho", "pi", "projector"))
        rank = int(round(float(np.trace(projector))))
        random = random_projector(projector, bank)
        if (manifest["source_sha256"]["targets"] != sha(file) or
                len(ids) != cfg["geometry_centers_per_bank"] or
                not np.array_equal(centers, raw["q"][ids.astype(int)]) or
                not np.isin(ids.astype(int), raw["train"]).all() or
                np.intersect1d(ids, raw["val"]).size or np.intersect1d(ids, raw["test"]).size or
                not np.isfinite(rho).all() or not np.allclose(pi.sum(axis=1), 1, atol=1e-8) or
                rank not in (2, 3) or abs(float(np.trace(random)) - rank) > 1e-8 or
                not np.allclose(random @ random, random, atol=1e-10)):
            raise ValueError(f"Kuramoto physical/random target contract differs: {bank}")
        locks.append({"bank": bank, "rank": rank,
                      "source_target_sha256": sha(file),
                      "source_manifest_sha256": sha(file.parent / "manifest.json")})
    report = {"status": STATUS, "config": cfg, "banks": locks,
              "source_hashes": {"config": sha(CONFIG), "source_summary": sha(SOURCE_SUMMARY),
                                "source_audit": sha(SOURCE_AUDIT), "dataset": sha(dataset),
                                "builder": sha(Path(__file__)),
                                "random_projector_code": sha(ROOT / "rebuttal/run_e06_same_backbone_kuramoto.py")},
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False}
    LOCK.write_text(json.dumps(report, indent=2) + "\n")
    return report


def build(bank):
    file = OUTPUT / str(bank) / "targets.npz"
    if file.exists():
        raise FileExistsError(file)
    lock = json.loads(LOCK.read_text())
    cfg = lock["config"]
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    source = source_target(bank)
    source_job, = (row for row in lock["banks"] if row["bank"] == bank)
    if (lock["status"] != STATUS or lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["source_summary"] != sha(SOURCE_SUMMARY) or
            lock["source_hashes"]["source_audit"] != sha(SOURCE_AUDIT) or
            lock["source_hashes"]["dataset"] != sha(dataset) or
            lock["source_hashes"]["builder"] != sha(Path(__file__)) or
            source_job["source_target_sha256"] != sha(source)):
        raise ValueError("Kuramoto random target source changed")
    with np.load(source, allow_pickle=False) as saved:
        ids = saved["center_indices"].astype(int)
        centers = saved["centers"].copy()
        rho = saved["rho"].copy()
        physical = saved["projector"].copy()
    random = random_projector(physical, bank)
    generated = build_geometry_banks(len(ids), raw["q"].shape[1],
                                     namespace=f"E04_R_kuramoto64_{bank}")
    tasks = []
    for start in range(0, len(ids), 32):
        stop = min(start + 32, len(ids))
        subset = GeometryBanks(generated.directions[start:stop],
                               generated.hutchinson[start:stop],
                               generated.dominant_latent[start:stop],
                               generated.complement_latent[start:stop])
        tasks.append((start, ("kuramoto64", centers[start:stop], raw["z"][ids[start:stop]],
                              raw["q_scale"], raw["z_scale"], random,
                              cfg["allocation_scale"], subset)))
    allocation = np.full((len(ids), 2), np.nan)
    valid = np.zeros(len(ids), dtype=bool)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=cfg["random_target_workers"]) as pool:
        futures = {pool.submit(_allocation_chunk, task): start for start, task in tasks}
        for future in as_completed(futures):
            start = futures[future]
            values, good, _ = future.result()
            allocation[start:start + len(values)] = values
            valid[start:start + len(values)] = good
    wall = time.perf_counter() - started
    if (not valid.all() or not np.isfinite(allocation).all() or
            np.any(allocation <= 0)):
        raise ValueError(f"Kuramoto random allocation invalid: {bank}")
    pi = allocation / allocation.sum(axis=1, keepdims=True)
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, center_indices=ids, centers=centers,
                        projector=random, rho=rho, pi=pi,
                        raw_allocation=allocation)
    report = {"status": "GYPJ_KURAMOTO_ALIGNED_RANDOM_BANK_READY",
              "bank": bank, "rank": source_job["rank"], "centers": len(ids),
              "direction_responses": len(ids) * 8,
              "hutchinson_probe_responses": len(ids) * 8 * 8,
              "random_allocation_wall_sec": wall,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK), "targets": sha(file),
                                "physical_targets": sha(source),
                                "builder": sha(Path(__file__))}}
    (file.parent / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def finalize():
    if (OUTPUT / "summary.json").exists():
        raise FileExistsError(OUTPUT / "summary.json")
    rows = []
    for bank in (101, 202, 303):
        file = OUTPUT / str(bank) / "targets.npz"
        report = json.loads((file.parent / "summary.json").read_text())
        if (report["status"] != "GYPJ_KURAMOTO_ALIGNED_RANDOM_BANK_READY" or
                report["source_hashes"]["lock"] != sha(LOCK) or
                report["source_hashes"]["targets"] != sha(file)):
            raise ValueError(f"Kuramoto random target bank incomplete: {bank}")
        rows.append(report)
    summary = {"status": "PASS_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGETS_READY",
               "banks": 3, "rows": rows,
               "test_or_holdout_used_for_selection": False,
               "submitted_appendix_j_certified": False,
               "source_hashes": {"lock": sha(LOCK), "builder": sha(Path(__file__))}}
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--bank", type=int, choices=(101, 202, 303))
    args = parser.parse_args()
    if args.prepare:
        result = prepare()
    elif args.finalize:
        result = finalize()
    elif args.bank is not None:
        result = build(args.bank)
    else:
        parser.error("choose --prepare, --bank, or --finalize")
    print(json.dumps({key: result[key] for key in
                      ("status", "bank", "rank", "banks") if key in result}, indent=2))


if __name__ == "__main__":
    main()
