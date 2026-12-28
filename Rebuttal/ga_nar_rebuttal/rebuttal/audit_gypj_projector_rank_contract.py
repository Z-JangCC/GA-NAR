"""Audit the actual projector rank used by the GypJ IEEE response bank."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays

META = ROOT / "data_store/geometry/ieee118_acpf_v2/geometry.json"
SOURCE_CONFIG = ROOT / "configs/e04j_allocation_hutch_v3_1024centers.json"
SOURCE_BANK = ROOT / "rebuttal_runs/E04J_IEEE_ALLOCATION_HUTCH_V3_1024CENTERS/response_bank.npz"
V14_TARGETS = ROOT / "rebuttal_runs/E06_GYPJ_V14_REVISED_TARGETS/geometry_targets.npz"
V14_REPORT = ROOT / "rebuttal_runs/E06_GYPJ_V14_REVISED_TARGETS/geometry_targets.json"

def audit(output):
    meta, config, report = [json.loads(path.read_text()) for path in
                            (META, SOURCE_CONFIG, V14_REPORT)]
    raw, _, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(SOURCE_BANK, allow_pickle=False) as saved:
        directions = saved["directions"]
        scores = saved["raw_allocation"]
    with np.load(V14_TARGETS, allow_pickle=False) as saved:
        target_projector = saved["projector"]
        legacy_pi = saved["pi"]
    actual_rank = int(round(float(np.trace(projector))))
    complement = np.eye(len(projector)) - projector
    dominant_leakage = float(np.max(np.linalg.norm(directions[:, :4] @ complement, axis=-1)))
    complement_leakage = float(np.max(np.linalg.norm(directions[:, 4:] @ projector, axis=-1)))
    if (actual_rank != meta["rank"] or actual_rank != 10 or
            not np.allclose(projector, target_projector, atol=1e-10) or
            dominant_leakage > 1e-8 or complement_leakage > 1e-8):
        raise ValueError("model projector and response direction source differ")
    dominant = scores[:, :4].mean(axis=(1, 2))
    other = scores[:, 4:].mean(axis=(1, 2))
    correct_pi = actual_rank * dominant / (actual_rank * dominant +
                                           (len(projector) - actual_rank) * other)
    result = {"status": "CONFIRMED_GYPJ_IEEE_RANK_AND_ALLOCATION_TARGET_CONTRACT_MISMATCH",
              "actual_projector_rank": actual_rank,
              "source_geometry_meta_rank": meta["rank"],
              "allocation_diagnostic_config_rank": config["rank"],
              "v14_target_report_rank": report["rank"],
              "dominant_direction_projector_leakage_max": dominant_leakage,
              "complement_direction_projector_leakage_max": complement_leakage,
              "v14_unweighted_pi_dominant_mean": float(legacy_pi[:, 0].mean()),
              "dimension_corrected_pi_dominant_mean": float(correct_pi.mean()),
              "dimension_corrected_pi_dominant_sample_sd": float(np.std(correct_pi, ddof=1)),
              "submitted_appendix_j_certified": False,
              "old_rank5_numeric_gate_valid_for_model_projector": False,
              "source_hashes": {"meta": sha(META), "source_config": sha(SOURCE_CONFIG),
                                "source_bank": sha(SOURCE_BANK),
                                "v14_targets": sha(V14_TARGETS),
                                "v14_report": sha(V14_REPORT),
                                "code": sha(Path(__file__))},
              "scope": "V14 GypJ model uses rank-10 projector; a rank-5 metadata/gate label and unweighted pi targets are inconsistent with the model projector and manuscript allocation formula. Original artifacts remain preserved as diagnostic history."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.out.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "actual_projector_rank", "allocation_diagnostic_config_rank",
                       "v14_unweighted_pi_dominant_mean", "dimension_corrected_pi_dominant_mean")}, indent=2))

if __name__ == "__main__":
    main()
