"""Post-hoc rank diagnostic on the independent complete-trace IEEE bank."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import project_response_operator
from rebuttal.run_e06_joint_operator import ROOT, sha

BANK = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_RANK10_COMPLETE_TRACE_GATE_V38/global_exact_bank.npz"
SOURCE = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_RANK10_COMPLETE_TRACE_GATE_V38/summary.json"
REPLAY = ROOT / "audits/gypj_ieee_rank10_complete_trace_gate_v38_replay.json"


def audit(out_json: Path, out_md: Path):
    if out_json.exists() or out_md.exists():
        raise FileExistsError("Rank-stability diagnostic output exists")
    summary = json.loads(SOURCE.read_text())
    replay = json.loads(REPLAY.read_text())
    if (summary["status"] != "FAIL_GYPJ_IEEE_RANK10_COMPLETE_TRACE_GATE_V38" or
            replay["status"] != "PASS_GYPJ_IEEE_RANK10_COMPLETE_TRACE_GATE_V38_NEGATIVE_REPLAY" or
            summary["source_hashes"]["global_bank"] != sha(BANK) or
            summary["rank"] != 10 or
            summary["passes"]["Q_sub"]):
        raise ValueError("Independent rank-10 source is not the audited failed bank")
    with np.load(BANK, allow_pickle=False) as saved:
        scores = saved["raw_scores"]
        directions = saved["directions"]
        center_indices = saved["center_indices"]
    n, probes, d = directions.shape
    if (scores.shape != (n, probes) or n != 1024 or d != 99 or probes != 198 or
            len(np.unique(center_indices)) != n or not np.isfinite(scores).all()):
        raise ValueError("Complete-trace response bank shape/quality differs")

    def eig(part):
        moment = np.einsum("nk,nki,nkj->ij", scores[part],
                           directions[part], directions[part]) / len(scores[part])
        return project_response_operator(moment)[1:]

    values, vectors = eig(slice(None))
    _, left = eig(slice(0, n // 2))
    _, right = eig(slice(n // 2, n))
    cumulative = np.cumsum(values) / values.sum()
    rows = []
    for rank in range(1, 16):
        overlap = float(np.linalg.norm(left[:, :rank].T @ right[:, :rank]) ** 2 / rank)
        gap = float((values[rank - 1] - values[rank]) / values[0])
        rows.append({
            "rank": rank,
            "cumulative_response_mass": float(cumulative[rank - 1]),
            "half_bank_subspace_stability": overlap,
            "normalized_eigengap": gap,
            "passes_original_0p90_stability_threshold": overlap >= .9,
        })
    if abs(rows[9]["half_bank_subspace_stability"] -
           summary["values"]["Q_sub"]) > 1e-10:
        raise ValueError("Rank-10 stability did not replay")
    free_mass_rank = int(np.searchsorted(cumulative, .9) + 1)
    if free_mass_rank != summary["values"]["free_mass_selected_rank"]:
        raise ValueError("Free 90%-mass rank did not replay")
    report = {
        "status": "POSTHOC_GYPJ_RANK_STABILITY_DIAGNOSTIC_NOT_CERTIFICATION",
        "rows": rows,
        "submitted_rank": 10,
        "submitted_rank_stability": rows[9]["half_bank_subspace_stability"],
        "free_90pct_mass_rank": free_mass_rank,
        "original_stability_threshold": .9,
        "source_hashes": {
            "bank": sha(BANK), "gate": sha(SOURCE), "replay": sha(REPLAY),
            "auditor": sha(Path(__file__)),
        },
        "claim_boundary": "Ranks were examined after this bank's result. Passing rows cannot be promoted to a prelocked gate or final-method claim.",
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# IEEE Complete-Trace Rank-Stability Diagnosis", "",
        "This is a post-hoc diagnostic on the already audited, independent "
        "1,024-center response bank. It recomputes the submitted rank-10 "
        "stability exactly, then shows how the same half-bank overlap changes "
        "with rank. No row in this sweep is a new protocol pass.", "",
        "| Rank | Cumulative response mass | Half-bank stability | Normalized eigengap | Meets 0.90 stability |",
        "|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['rank']} | {row['cumulative_response_mass']:.6f} | "
            f"{row['half_bank_subspace_stability']:.6f} | "
            f"{row['normalized_eigengap']:.6f} | "
            f"{'yes' if row['passes_original_0p90_stability_threshold'] else 'no'} |"
        )
    lines.extend([
        "",
        f"The submitted rank-10 half-bank stability is "
        f"{rows[9]['half_bank_subspace_stability']:.6f}, below 0.90. "
        f"The unconstrained 90%-mass rule selects rank {free_mass_rank} "
        "on this bank. These observations isolate subspace/rank stability "
        "as the failing requirement, but selecting another row from this "
        "table would be post-outcome rank selection. A revised rank rule "
        "requires a fresh independent confirmation under a new prelock.",
        "",
    ])
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines))
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.json.resolve(), args.markdown.resolve())
    print(json.dumps({
        "status": result["status"],
        "submitted_rank_stability": result["submitted_rank_stability"],
        "free_90pct_mass_rank": result["free_90pct_mass_rank"],
    }, indent=2))


if __name__ == "__main__":
    main()
