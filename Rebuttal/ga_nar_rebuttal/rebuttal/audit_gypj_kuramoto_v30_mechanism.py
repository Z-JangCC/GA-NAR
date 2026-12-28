"""Quantify validation-only modulation effects in the Kuramoto bank series."""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_kuramoto_aligned_v29 import TARGET_SUMMARY, target_arrays
from rebuttal.verify_gypj_kuramoto_aligned_v29 import BANKS, SEEDS, checkpoint

V29 = ROOT / "rebuttal_runs/E06_GYPJ_KURAMOTO_ALIGNED_EVAL_V29/summary.json"
V29_REPLAY = ROOT / "audits/gypj_kuramoto_aligned_v29_holdout_verification.json"


def audit(output):
    if output.exists():
        raise FileExistsError(output)
    summary, replay = json.loads(V29.read_text()), json.loads(V29_REPLAY.read_text())
    if (summary["status"] != "GYPJ_KURAMOTO_ALIGNED_V29_HOLDOUT_EVALUATED_EXPLORATORY" or
            replay["status"] != "PASS_GYPJ_KURAMOTO_ALIGNED_V29_HOLDOUT_REPLAY_EXPLORATORY" or
            replay["source_hashes"]["evaluation"] != sha(V29) or
            summary["test_or_holdout_used_for_selection"]):
        raise ValueError("Kuramoto V29 source/replay differs")
    raw, _, _, _, _, _, _, _ = system_arrays("kuramoto64")
    val = raw["val"].astype(int)[:128]
    x = torch.as_tensor(((raw["q"][val] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32))
    rows = []
    for bank in BANKS:
        for mode in ("physics", "generic"):
            _, _, rho, pi, projector = target_arrays(bank, mode)
            for seed in SEEDS:
                net, metrics, checkpoint_file = checkpoint(bank, mode, seed, raw)
                net.float().eval()
                with torch.no_grad():
                    prediction = net(x)
                    backbone = net.backbone(x)
                output_delta_rms = float((prediction - backbone).square().mean().sqrt())
                backbone_rms = float(backbone.square().mean().sqrt())
                ratio = output_delta_rms / (backbone_rms + 1e-12)
                rows.append({"bank": bank, "mode": mode, "seed": seed,
                             "best_epoch": metrics["best_epoch"],
                             "epochs_completed": metrics["epochs_completed"],
                             "output_delta_rms_relative_to_own_backbone": ratio,
                             "output_delta_rms": output_delta_rms,
                             "rho_target_sample_sd": float(np.std(rho, ddof=1)),
                             "pi_dominant_target_sample_sd": float(np.std(pi[:, 0], ddof=1)),
                             "gate_tanh": net.modulator.gates.detach().tanh().numpy().tolist(),
                             "checkpoint_sha256": sha(checkpoint_file)})
    report = {"status": "PASS_GYPJ_KURAMOTO_V30_VALIDATION_MODULATION_DIAGNOSTIC",
              "jobs": len(rows), "rows": rows,
              "best_epoch_range": [min(row["best_epoch"] for row in rows),
                                   max(row["best_epoch"] for row in rows)],
              "epochs_completed_range": [min(row["epochs_completed"] for row in rows),
                                         max(row["epochs_completed"] for row in rows)],
              "output_delta_relative_range": [
                  min(row["output_delta_rms_relative_to_own_backbone"] for row in rows),
                  max(row["output_delta_rms_relative_to_own_backbone"] for row in rows)],
              "output_delta_relative_median": statistics.median(
                  row["output_delta_rms_relative_to_own_backbone"] for row in rows),
              "sample_split": "original validation first 128 inputs",
              "test_or_holdout_used_for_selection": False,
              "submitted_appendix_j_certified": False,
              "source_hashes": {"v29_summary": sha(V29), "v29_replay": sha(V29_REPLAY),
                                "targets": sha(TARGET_SUMMARY), "audit_code": sha(Path(__file__))},
              "scope": "Post-V29 validation-only mechanism audit. Tiny output shifts and early best epochs can motivate a separately locked training-protocol test but do not invalidate or replace the negative V29 holdout result."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "jobs", "best_epoch_range", "output_delta_relative_range")}, indent=2))


if __name__ == "__main__":
    main()
