"""Independently reconstruct all dimension-corrected IEEE rho/pi targets."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays

CONFIG = ROOT / "configs/gypj_e06_ieee_dimension_corrected_v18.json"
LOCK = ROOT / "configs/gypj_e06_ieee_dimension_corrected_target_locked_v18.json"
AUDIT = ROOT / "audits/gypj_ieee_projector_rank_contract_v18.json"
PHYSICAL_BANK = ROOT / "rebuttal_runs/E04J_IEEE_ALLOCATION_HUTCH_V3_1024CENTERS/response_bank.npz"
RANDOM_ROOT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_TARGETS_V14"
TARGETS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_DIMENSION_CORRECTED_TARGETS_V18"

def verify(output):
    config, lock, rank_audit = [json.loads(path.read_text()) for path in (CONFIG, LOCK, AUDIT)]
    summary = json.loads((TARGETS / "summary.json").read_text())
    if (lock["status"] != "LOCKED_E06_IEEE_DIMENSION_CORRECTED_TARGETS_V18" or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["rank_audit"] != sha(AUDIT) or
            summary["status"] != "E06_IEEE_DIMENSION_CORRECTED_V18_TARGETS_READY" or
            summary["source_hashes"]["lock"] != sha(LOCK) or
            rank_audit["actual_projector_rank"] != 10):
        raise ValueError("corrected target evidence chain differs")
    raw, centers, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(PHYSICAL_BANK, allow_pickle=False) as saved:
        response = saved["raw_allocation"]
        center_ids = saved["center_indices"].astype(int)
    rank, dimension = config["projector_rank"], config["input_dimension"]
    if rank != int(round(float(np.trace(projector)))):
        raise ValueError("weighting rank differs from model projector")
    dominant = response[:, :4].mean(axis=(1, 2))
    complement = response[:, 4:].mean(axis=(1, 2))
    weighted = rank * dominant + (dimension - rank) * complement
    normalizer = float(weighted.mean())
    expected_rho = weighted / (weighted + normalizer)
    expected_physical_pi = np.stack((rank * dominant / weighted,
                                     (dimension - rank) * complement / weighted), axis=1)
    rows = []
    for mode, seed in [("physical", None)] + [("random", value) for value in config["seeds"]]:
        file = (TARGETS / "physical" / "targets.npz" if mode == "physical" else
                TARGETS / "random" / str(seed) / "targets.npz")
        source_row, = (row for row in summary["rows"]
                       if row["variant"] == mode and row["seed"] == seed)
        if source_row["targets_sha256"] != sha(file):
            raise ValueError(f"target artifact hash differs: {mode}/{seed}")
        with np.load(file, allow_pickle=False) as saved:
            center_error = not np.array_equal(saved["centers"], centers)
            ids_error = not np.array_equal(saved["center_indices"], center_ids)
            rho = saved["rho"]
            pi = saved["pi"]
            saved_projector = saved["projector"]
            saved_normalizer = float(saved["rho_normalizer"])
        if center_error or ids_error or abs(saved_normalizer - normalizer) > 1e-10:
            raise ValueError(f"target centers/normalizer differ: {mode}/{seed}")
        if mode == "physical":
            expected_pi = expected_physical_pi
            expected_projector = projector
        else:
            old_file = RANDOM_ROOT / str(seed) / "targets.npz"
            if lock["random_source_hashes"][str(seed)] != sha(old_file):
                raise ValueError("old random target bank changed")
            with np.load(old_file, allow_pickle=False) as saved:
                old_pi = saved["pi"]
                expected_projector = saved["projector"]
            denominator = rank * old_pi[:, 0] + (dimension - rank) * old_pi[:, 1]
            expected_pi = np.stack((rank * old_pi[:, 0] / denominator,
                                    (dimension - rank) * old_pi[:, 1] / denominator), axis=1)
        error = max(float(np.max(np.abs(rho - expected_rho))),
                    float(np.max(np.abs(pi - expected_pi))),
                    float(np.max(np.abs(saved_projector - expected_projector))))
        if error > 1e-10 or not np.isfinite(rho).all() or not np.isfinite(pi).all():
            raise ValueError(f"dimension-corrected target replay failed: {mode}/{seed}")
        rows.append({"mode": mode, "seed": seed,
                     "max_target_abs_error": error, "projector_rank": rank,
                     "pi_dominant_mean": float(pi[:, 0].mean()),
                     "targets_sha256": sha(file)})
    report = {"status": "PASS_E06_IEEE_DIMENSION_CORRECTED_V18_TARGET_REPLAY",
              "rows": rows, "targets": len(rows),
              "max_target_abs_error": max(row["max_target_abs_error"] for row in rows),
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"config": sha(CONFIG), "lock": sha(LOCK),
                                "rank_audit": sha(AUDIT),
                                "target_summary": sha(TARGETS / "summary.json"),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "targets", "max_target_abs_error")}, indent=2))

if __name__ == "__main__":
    main()
