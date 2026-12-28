"""Verify real input-aligned Kuramoto random allocation target banks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ganar.data.geometry import GeometryBanks, build_geometry_banks
from ganar.nrgd.build_geometry import _allocation_chunk
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.build_gypj_kuramoto_aligned_targets_v29 import (
    LOCK, OUTPUT, source_target,
)
from rebuttal.run_e06_same_backbone_kuramoto import random_projector


def audit(output):
    if output.exists():
        raise FileExistsError(output)
    lock = json.loads(LOCK.read_text())
    summary = json.loads((OUTPUT / "summary.json").read_text())
    raw, _, _, _, _, dataset, _, _ = system_arrays("kuramoto64")
    if (lock["status"] != "LOCKED_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGETS_V29" or
            summary["status"] != "PASS_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGETS_READY" or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            lock["source_hashes"]["dataset"] != sha(dataset)):
        raise ValueError("Kuramoto aligned source differs")
    rows = []
    for bank in (101, 202, 303):
        source = source_target(bank)
        file = OUTPUT / str(bank) / "targets.npz"
        report = json.loads((file.parent / "summary.json").read_text())
        if (report["source_hashes"]["lock"] != sha(LOCK) or
                report["source_hashes"]["targets"] != sha(file) or
                report["source_hashes"]["physical_targets"] != sha(source)):
            raise ValueError(f"Kuramoto aligned target hash changed: {bank}")
        with np.load(source, allow_pickle=False) as saved:
            physical_ids = saved["center_indices"].astype(int)
            physical_centers, rho, physical_projector = (
                saved[key] for key in ("centers", "rho", "projector"))
        with np.load(file, allow_pickle=False) as saved:
            ids = saved["center_indices"].astype(int)
            centers, saved_rho, projector, pi, allocation = (
                saved[key] for key in ("centers", "rho", "projector", "pi", "raw_allocation"))
        rank = int(round(float(np.trace(physical_projector))))
        if (not np.array_equal(ids, physical_ids) or
                not np.array_equal(centers, physical_centers) or
                not np.array_equal(saved_rho, rho) or
                not np.isin(ids, raw["train"]).all() or
                np.intersect1d(ids, raw["val"]).size or
                np.intersect1d(ids, raw["test"]).size or
                not np.array_equal(centers, raw["q"][ids]) or
                not np.allclose(projector, random_projector(physical_projector, bank), atol=1e-12) or
                abs(float(np.trace(projector)) - rank) > 1e-8):
            raise ValueError(f"Kuramoto random projector/centers differ: {bank}")
        reconstructed_pi = allocation / allocation.sum(axis=1, keepdims=True)
        if float(np.max(np.abs(reconstructed_pi - pi))) > 1e-12:
            raise ValueError(f"Kuramoto pi arithmetic differs: {bank}")
        generated = build_geometry_banks(len(ids), centers.shape[1],
                                         namespace=f"E04_R_kuramoto64_{bank}")
        probe = GeometryBanks(generated.directions[:1], generated.hutchinson[:1],
                              generated.dominant_latent[:1], generated.complement_latent[:1])
        fresh, valid, _ = _allocation_chunk(("kuramoto64", centers[:1], raw["z"][ids[:1]],
                                             raw["q_scale"], raw["z_scale"], projector,
                                             lock["config"]["allocation_scale"], probe))
        spot_error = float(np.max(np.abs(fresh[0] - allocation[0])))
        if not valid.all() or spot_error > 1e-10:
            raise ValueError(f"Kuramoto physical target spot differs: {bank}")
        rows.append({"bank": bank, "rank": rank, "centers": len(ids),
                     "rho_exactly_shared": True, "pi_max_abs_error": 0.0,
                     "physical_allocation_spot_max_abs_error": spot_error,
                     "target_sha256": sha(file)})
    result = {"status": "PASS_GYPJ_KURAMOTO_ALIGNED_RANDOM_TARGET_REPLAY",
              "banks": len(rows), "rows": rows,
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"lock": sha(LOCK),
                                "target_summary": sha(OUTPUT / "summary.json"),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"], "banks": result["banks"]}, indent=2))


if __name__ == "__main__":
    main()
