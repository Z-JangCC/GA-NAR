"""Check whether the first E06 matrix actually loaded paired PM anchors."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit(workspace: Path, output: Path) -> dict:
    workspace, output = workspace.resolve(), output.resolve()
    old_source = workspace / "ganar_reproducibility"
    old_runs = workspace / "Rebuttal/ga_nar_rebuttal/rebuttal_runs/E06_EXPLORATORY_RELEASE_PROTOCOL/results"
    warm_source = workspace / "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE"
    rows = []
    for system in SYSTEMS:
        for method in ("generic_geometry_relu", "ganar_relu"):
            for seed in SEEDS:
                missing_at_launch = old_source / "ganar_lw_independent/results" / system / "pm_relu" / str(seed) / "checkpoint.pt"
                expected_warm = warm_source / "ganar_lw_independent/results" / system / "pm_relu" / str(seed) / "checkpoint.pt"
                checkpoint = old_runs / system / method / str(seed) / "checkpoint.pt"
                if missing_at_launch.exists() or not expected_warm.is_file() or not checkpoint.is_file():
                    raise ValueError(f"E06 warm-source audit inputs changed: {system}/{method}/{seed}")
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
                warm = torch.load(expected_warm, map_location="cpu", weights_only=False)["state_dict"]
                compared = [key for key in warm if "anchor." + key in saved]
                if not compared:
                    raise ValueError(f"E06 anchor state cannot be compared: {checkpoint}")
                max_difference = max(float((saved["anchor." + key] -
                                            warm[key].to(saved["anchor." + key].dtype)).abs().max())
                                     for key in compared)
                rows.append({"system": system, "method": method, "seed": seed,
                             "warm_checkpoint_present_at_launch": False,
                             "warm_anchor_matches_expected_pm": max_difference == 0.0,
                             "max_anchor_abs_difference": max_difference,
                             "compared_state_keys": len(compared),
                             "checkpoint_sha256": sha(checkpoint),
                             "expected_warm_sha256": sha(expected_warm)})
    report = {"status": "FIRST_E06_MATRIX_MISSING_PAIRED_WARM_START",
              "adapter_jobs": len(rows),
              "warm_checkpoints_present_at_launch": 0,
              "warm_anchor_matches_expected_pm": sum(row["warm_anchor_matches_expected_pm"] for row in rows),
              "old_source_root": str(old_source),
              "test_used_for_selection": False,
              "same_protocol_fair_baseline": False,
              "paper_faithful_result": False,
              "rows": rows,
              "code_sha256": sha(Path(__file__)),
              "scope": "The first 27-run E06 matrix used a source root without paired PM checkpoints. Its 18 anchor-based jobs silently skipped the warm start, so it is not a same-protocol comparator. Preserve its metrics as an invalid diagnostic."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.workspace, args.out)
    print(json.dumps({key: report[key] for key in
                      ("status", "adapter_jobs", "warm_checkpoints_present_at_launch",
                       "warm_anchor_matches_expected_pm")}, indent=2))


if __name__ == "__main__":
    main()
