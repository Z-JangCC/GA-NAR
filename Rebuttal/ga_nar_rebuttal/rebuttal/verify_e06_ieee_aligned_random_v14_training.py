"""Replay aligned-random DeepONet validation checkpoints before test access."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, state_sha, system_arrays
from rebuttal.run_e06_ieee_aligned_random_v14 import LOCK, PARENT, TARGETS

TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_V14"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_aligned_random_holdout_locked_v14.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_HOLDOUT_V14/label_quality.json"

def verify(output):
    manifest = json.loads(LOCK.read_text())
    parent = json.loads(PARENT.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    quality = json.loads(QUALITY.read_text())
    if (manifest["status"] != "LOCKED_E06_IEEE_ALIGNED_RANDOM_TRAINING_V14" or
            manifest["parent_v3_manifest_sha256"] != sha(PARENT) or
            manifest["target_summary_sha256"] != sha(TARGETS / "summary.json") or
            holdout["status"] != "LOCKED_E06_IEEE_ALIGNED_RANDOM_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(LOCK) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(QUALITY.with_name("labels.npz")) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("aligned-random validation chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if parent["source_hashes"]["dataset"] != sha(dataset) or parent["source_hashes"]["geometry"] != sha(geometry):
        raise ValueError("physical source changed")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    validation = raw["val"].astype(int)
    xv, yv = torch.as_tensor(x[validation]), torch.as_tensor(y[validation])
    rows = []
    for seed in manifest["config"]["seeds"]:
        original_job, = (row for row in manifest["jobs"] if row["seed"] == seed)
        folder = TRAINING / "aligned_random" / str(seed)
        checkpoint = folder / "checkpoint.pt"
        metrics = json.loads((folder / "metrics.json").read_text())
        if (metrics["manifest_sha256"] != sha(LOCK) or
                metrics["checkpoint_sha256"] != sha(checkpoint) or
                metrics["test_or_holdout_used_for_selection"] or
                metrics["trainable_parameters"] !=
                original_job["original_trainable_parameters"] + original_job["adapter_parameters"]):
            raise ValueError(f"random checkpoint binding differs: {seed}")
        model = make_network("ieee118_acpf", "generic", seed, raw, projector)
        if state_sha(model.backbone.state_dict()) != original_job["initial_backbone_sha256"]:
            raise ValueError(f"random backbone initialization differs: {seed}")
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        model.float().eval()
        with torch.no_grad():
            score = float(np.mean([((model(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                   for i in range(0, len(xv), 256)]))
        if abs(score - metrics["best_validation_mse"]) > 2e-8:
            raise ValueError(f"random validation replay differs: {seed}")
        rows.append({"seed": seed, "validation_mse": score,
                     "best_epoch": metrics["best_epoch"], "checkpoint_sha256": sha(checkpoint)})
    report = {"status": "PASS_E06_IEEE_ALIGNED_RANDOM_V14_VALIDATION_REPLAY_HOLDOUT_UNREAD",
              "jobs": len(rows), "rows": rows, "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(LOCK), "parent": sha(PARENT),
                                "holdout": sha(HOLDOUT), "quality": sha(QUALITY),
                                "verifier": sha(Path(__file__))}}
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
