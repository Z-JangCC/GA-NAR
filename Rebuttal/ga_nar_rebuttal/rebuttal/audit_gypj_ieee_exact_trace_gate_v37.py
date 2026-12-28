"""Independent replay audit for the V37 complete-orthonormal exact-trace gate."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rebuttal.run_e06_joint_operator import ROOT
from rebuttal.run_gypj_ieee_exact_trace_gate_v37 import CONFIG, audit_gate, sha

OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_EXACT_TRACE_GATE_V37"
DATASET = ROOT / "data_store/processed/ieee118_acpf_v2/dataset.npz"


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    summary_path = OUTPUT / "summary.json"
    global_path = OUTPUT / "global_exact_bank.npz"
    allocation_path = OUTPUT / "allocation_exact_bank.npz"
    config = json.loads(CONFIG.read_text())
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != "PASS_GYPJ_IEEE_EXACT_TRACE_GATE_V37" or
            not summary["all_numeric_pass"] or summary["test_used_for_selection"] or
            summary["gate_result_used_to_select_scale_or_rank"] or
            summary["original_appendix_j_certified"]):
        raise ValueError("V37 gate is not a locked positive revised-method result")
    with np.load(DATASET, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    with np.load(global_path, allow_pickle=False) as global_bank:
        global_ids = global_bank["center_indices"].astype(int)
        global_dirs = global_bank["directions"].astype(np.float64)
        global_scores = global_bank["raw_scores"].astype(np.float64)
        global_residuals = global_bank["center_residuals"].astype(np.float64)
    with np.load(allocation_path, allow_pickle=False) as allocation_bank:
        allocation_ids = allocation_bank["center_indices"].astype(int)
        allocation_dirs = allocation_bank["directions"].astype(np.float64)
        allocation_scores = allocation_bank["raw_scores"].astype(np.float64)
        allocation_residuals = allocation_bank["center_residuals"].astype(np.float64)
    if (global_dirs.shape != (1024, 198, 99) or global_scores.shape != global_dirs.shape[:2] or
            allocation_dirs.shape != (1024, 198, 99) or allocation_scores.shape != allocation_dirs.shape[:2] or
            not np.array_equal(global_ids, allocation_ids) or
            not np.isin(global_ids, train).all() or
            np.intersect1d(global_ids, val).size or np.intersect1d(global_ids, test).size or
            not np.isfinite(global_scores).all() or not np.isfinite(allocation_scores).all() or
            float(max(global_residuals.max(), allocation_residuals.max())) > 1e-8):
        raise ValueError("V37 bank shape, split, or physical-state contract differs")
    for bank, width in ((global_dirs, 99), (allocation_dirs, 99)):
        for basis_start in (0, width):
            basis = bank[:, basis_start:basis_start + width]
            gram = np.einsum("nki,nli->nkl", basis, basis)
            if float(np.max(np.abs(gram - np.eye(99)))) > 2e-10:
                raise ValueError("V37 full-space basis is not orthonormal")
    with np.load(ROOT / config["source_projector"], allow_pickle=False) as source:
        source_projector = source["projector"].copy()
    eigvals, eigvecs = np.linalg.eigh(source_projector)
    dominant_basis, complement_basis = eigvecs[:, eigvals > .5], eigvecs[:, eigvals <= .5]
    for center in allocation_dirs:
        if (np.max(np.abs(center[:4] @ complement_basis)) > 2e-10 or
                np.max(np.abs(center[99:103] @ complement_basis)) > 2e-10 or
                np.max(np.abs(center[4:99] @ dominant_basis)) > 2e-10 or
                np.max(np.abs(center[103:] @ dominant_basis)) > 2e-10):
            raise ValueError("V37 allocation basis is not in the declared subspaces")
    estimated, values, passes = audit_gate(
        config, global_scores, global_dirs, allocation_scores, config["rank"], source_projector)
    if not all(passes.values()):
        raise ValueError(f"V37 replay no longer passes: {passes}")
    for key, value in values.items():
        if not np.isclose(value, summary["values"][key], rtol=0, atol=1e-10):
            raise ValueError(f"V37 metric changed: {key}")
    result = {
        "status": "PASS_GYPJ_IEEE_EXACT_TRACE_GATE_V37_REPLAY",
        "source_hashes": {
            "config": sha(CONFIG), "summary": sha(summary_path),
            "global_bank": sha(global_path), "allocation_bank": sha(allocation_path),
            "source_projector": sha(ROOT / config["source_projector"]),
            "audit_code": sha(Path(__file__)),
        },
        "values": values,
        "passes": passes,
        "train_only": True,
        "test_used_for_selection": False,
        "original_appendix_j_certified": False,
        "claim_scope": "Independent replay of the revised complete-orthonormal exact-trace R4 geometry gate; no submitted rank-10 or Appendix J certification.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"], "passes": result["passes"]}, indent=2))


if __name__ == "__main__":
    main()
