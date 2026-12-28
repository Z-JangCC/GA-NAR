"""Replay audit for the fixed submitted rank-10 exact-trace diagnostic."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rebuttal.run_e06_joint_operator import ROOT, sha
from rebuttal.run_gypj_ieee_rank10_complete_trace_gate_v38 import CONFIG

OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_RANK10_COMPLETE_TRACE_GATE_V38"


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    summary_path = OUTPUT / "summary.json"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "FAIL_GYPJ_IEEE_RANK10_COMPLETE_TRACE_GATE_V38" or
            summary["test_used_for_selection"] or summary["gate_result_used_to_select_scale_or_rank"] or
            summary["original_appendix_j_certified"] or summary["passes"]["Q_sub"]):
        raise ValueError("V38 does not preserve the submitted-rank negative result")
    with np.load(OUTPUT / "global_exact_bank.npz", allow_pickle=False) as global_bank:
        global_ids = global_bank["center_indices"].astype(int)
        global_dirs = global_bank["directions"].astype(float)
        global_scores = global_bank["raw_scores"].astype(float)
    with np.load(OUTPUT / "allocation_exact_bank.npz", allow_pickle=False) as local_bank:
        local_ids = local_bank["center_indices"].astype(int)
        local_dirs = local_bank["directions"].astype(float)
        local_scores = local_bank["raw_scores"].astype(float)
    with np.load(ROOT / "data_store/processed/ieee118_acpf_v2/dataset.npz", allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    if (global_dirs.shape != (1024, 198, 99) or local_dirs.shape != (1024, 198, 99) or
            global_scores.shape != (1024, 198) or local_scores.shape != (1024, 198) or
            not np.array_equal(global_ids, local_ids) or not np.isin(global_ids, train).all() or
            np.intersect1d(global_ids, val).size or np.intersect1d(global_ids, test).size or
            not np.isfinite(global_scores).all() or not np.isfinite(local_scores).all()):
        raise ValueError("V38 bank split or shape changed")
    result = {
        "status": "PASS_GYPJ_IEEE_RANK10_COMPLETE_TRACE_GATE_V38_NEGATIVE_REPLAY",
        "source_hashes": {
            "config": sha(CONFIG), "summary": sha(summary_path),
            "global_bank": sha(OUTPUT / "global_exact_bank.npz"),
            "allocation_bank": sha(OUTPUT / "allocation_exact_bank.npz"),
            "audit_code": sha(Path(__file__)),
        },
        "values": summary["values"],
        "passes": summary["passes"],
        "failed_necessary_criterion": "Q_sub",
        "source_projector_overlap": summary["values"]["source_projector_overlap"],
        "free_mass_selected_rank": summary["values"]["free_mass_selected_rank"],
        "train_only": True,
        "test_used_for_selection": False,
        "original_appendix_j_certified": False,
        "claim_scope": "Exact-trace negative diagnostic for the submitted 90%-mass rank-10 projector; it does not alter the submitted method or certify Appendix J.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"], "failed_necessary_criterion": result["failed_necessary_criterion"], "free_mass_selected_rank": result["free_mass_selected_rank"]}, indent=2))


if __name__ == "__main__": main()
