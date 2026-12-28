"""Replay corrected-target DeepONet validation before holdout evaluation."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.run_e06_ieee_dimension_corrected_v18 import LOCK, PARENT, TARGETS, make_mode, target_path

TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_DIMENSION_CORRECTED_V18"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_dimension_corrected_holdout_locked_v18.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_DIMENSION_CORRECTED_HOLDOUT_V18/label_quality.json"
TARGET_AUDIT = ROOT / "audits/gypj_e06_ieee_dimension_corrected_v18_target_verification.json"

def verify(output):
    manifest, parent, holdout, quality, target_audit = [json.loads(path.read_text()) for path in
        (LOCK, PARENT, HOLDOUT, QUALITY, TARGET_AUDIT)]
    if (manifest["status"] != "LOCKED_E06_IEEE_DIMENSION_CORRECTED_TRAINING_V18" or
            manifest["parent_v3_sha256"] != sha(PARENT) or
            manifest["target_summary_sha256"] != sha(TARGETS / "summary.json") or
            holdout["status"] != "LOCKED_E06_IEEE_DIMENSION_CORRECTED_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(LOCK) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(QUALITY.with_name("labels.npz")) or
            any(quality["exact_input_overlaps"].values()) or
            target_audit["status"] != "PASS_E06_IEEE_DIMENSION_CORRECTED_V18_TARGET_REPLAY" or
            target_audit["source_hashes"]["target_summary"] != sha(TARGETS / "summary.json")):
        raise ValueError("corrected training/target/holdout chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (parent["source_hashes"]["dataset"] != sha(dataset) or
            parent["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("physical source changed")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    val = raw["val"].astype(int)
    xv, yv = torch.as_tensor(x[val]), torch.as_tensor(y[val])
    rows = []
    for seed in manifest["config"]["seeds"]:
        parent_job, = (job for job in parent["jobs"] if job["seed"] == seed)
        new_job, = (job for job in manifest["v18_jobs"] if job["seed"] == seed)
        for mode in ("physical_corrected", "random_corrected"):
            target_file = target_path(mode, seed)
            if new_job["target_hashes"][mode] != sha(target_file):
                raise ValueError(f"corrected training targets changed: {mode}/{seed}")
            folder = TRAINING / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["manifest_sha256"] != sha(LOCK) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"] or
                    metrics["trainable_parameters"] !=
                    parent_job["original_trainable_parameters"] + parent_job["adapter_parameters"]):
                raise ValueError(f"corrected checkpoint metadata differs: {mode}/{seed}")
            model = make_mode(mode, seed, raw, projector)
            if state_sha(model.backbone.state_dict()) != parent_job["initial_backbone_sha256"]:
                raise ValueError(f"corrected backbone initialization differs: {mode}/{seed}")
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            model.float().eval()
            with torch.no_grad():
                score = float(np.mean([((model(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                       for i in range(0, len(xv), 256)]))
            if abs(score - metrics["best_validation_mse"]) > 2e-8:
                raise ValueError(f"corrected validation differs: {mode}/{seed}")
            rows.append({"mode": mode, "seed": seed, "validation_mse": score,
                         "best_epoch": metrics["best_epoch"], "checkpoint_sha256": sha(checkpoint)})
    report = {"status": "PASS_E06_IEEE_DIMENSION_CORRECTED_V18_VALIDATION_REPLAY_HOLDOUT_UNREAD",
              "jobs": len(rows), "rows": rows, "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(LOCK), "holdout": sha(HOLDOUT),
                                "parent": sha(PARENT), "quality": sha(QUALITY),
                                "target_audit": sha(TARGET_AUDIT), "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.out.resolve())
    print(json.dumps({"status": result["status"], "jobs": result["jobs"]}, indent=2))

if __name__ == "__main__":
    main()
