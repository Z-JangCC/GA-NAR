"""Replay paired PINN validation scores before accessing holdout labels."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from rebuttal.run_e06_joint_operator import ROOT, sha, state_sha, system_arrays
from rebuttal.run_independent_pinn_paired_v13 import MANIFEST, CONFIG, INDICES, STATUS, make_model, backbone_state

TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_V13"
HOLDOUT = ROOT / "configs/gypj_e06_independent_pinn_paired_holdout_locked_v13.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_INDEPENDENT_PINN_PAIRED_HOLDOUT_V13/label_quality.json"

def verify(output):
    manifest, holdout, quality = [json.loads(path.read_text()) for path in (MANIFEST, HOLDOUT, QUALITY)]
    if (manifest["status"] != STATUS or manifest["source_hashes"]["config"] != sha(CONFIG) or
            manifest["source_hashes"]["indices"] != sha(INDICES) or
            holdout["source_hashes"]["training_lock"] != sha(MANIFEST) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(QUALITY.with_name("labels.npz")) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("PINN validation evidence chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (manifest["source_hashes"]["dataset"] != sha(dataset) or
            manifest["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("PINN data or geometry changed")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    val = raw["val"].astype(int)
    xv, yv = torch.as_tensor(x[val]), torch.as_tensor(y[val])
    rows = []
    for seed in manifest["config"]["seeds"]:
        expected, = (job for job in manifest["jobs"] if job["seed"] == seed)
        for mode in manifest["config"]["modes"]:
            model = make_model(mode, seed, projector)
            if state_sha(backbone_state(model)) != expected["initial_backbone_sha256"]:
                raise ValueError(f"PINN initial backbone mismatch: {mode}/{seed}")
            if mode != "original" and state_sha(dict(model.modulator.named_parameters())) != expected["initial_adapter_sha256"]:
                raise ValueError(f"PINN initial adapter mismatch: {mode}/{seed}")
            folder = TRAINING / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["manifest_sha256"] != sha(MANIFEST) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"] or
                    metrics["extra_residual_calls"] !=
                    metrics["epochs_completed"] * 8 or
                    metrics["trainable_parameters"] != expected[
                        "original_parameters" if mode == "original" else "augmented_parameters"]):
                raise ValueError(f"PINN training metadata mismatch: {mode}/{seed}")
            model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            model.float().eval()
            with torch.no_grad():
                score = float(np.mean([((model(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                       for i in range(0, len(xv), 256)]))
            if abs(score - metrics["best_validation_mse"]) > 2e-8:
                raise ValueError(f"PINN validation replay mismatch: {mode}/{seed}")
            rows.append({"mode": mode, "seed": seed, "validation_mse": score,
                         "checkpoint_sha256": sha(checkpoint), "best_epoch": metrics["best_epoch"],
                         "extra_residual_calls": metrics["extra_residual_calls"]})
    if len(rows) != 9:
        raise ValueError("incomplete PINN training matrix")
    report = {"status": "PASS_GYPJ_PINN_V13_VALIDATION_REPLAY_HOLDOUT_UNREAD",
              "jobs": len(rows), "rows": rows, "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(MANIFEST), "holdout": sha(HOLDOUT),
                                "quality": sha(QUALITY), "verifier": sha(Path(__file__))}}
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
