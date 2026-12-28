"""Replay V7 new-scale validation checkpoints before holdout evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_ieee_softplus_scale_grid_v7 import (
    CONFIG, INDICES, PARENT, ROOT, STATUS, SUITE, manifest_path, network_at)
from rebuttal.run_e06_joint_operator import sha, state_sha, system_arrays


HOLDOUT = ROOT / "configs/gypj_e06_ieee_softplus_grid_holdout_locked_v7.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_GRID_HOLDOUT_V7/label_quality.json"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_GRID_V7"
NEW_SCALES = (0.001, 0.003, 0.005, 0.03)


def verify(output: Path):
    suite, config = json.loads(SUITE.read_text()), json.loads(CONFIG.read_text())
    holdout, quality = json.loads(HOLDOUT.read_text()), json.loads(QUALITY.read_text())
    if (suite["status"] != "LOCKED_E06_IEEE_SOFTPLUS_SCALE_GRID_V7_BEFORE_TRAINING" or
            suite["config_sha256"] != sha(CONFIG) or suite["runner_sha256"] != sha(
                ROOT / "rebuttal/run_e06_ieee_softplus_scale_grid_v7.py") or
            holdout["status"] != "LOCKED_IEEE_SOFTPLUS_SCALE_GRID_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(SUITE) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(QUALITY.with_name("labels.npz")) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V7 training/holdout lock differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    parent = json.loads(PARENT.read_text())
    if (parent["source_hashes"]["dataset"] != sha(dataset) or
            parent["source_hashes"]["geometry"] != sha(geometry) or
            parent["source_hashes"]["indices"] != sha(INDICES)):
        raise ValueError("V7 physical source changed")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    val = raw["val"].astype(int)
    xv, yv = torch.as_tensor(x[val]), torch.as_tensor(y[val])
    rows = []
    for scale in NEW_SCALES:
        for mode in ("physics", "noaux"):
            manifest_file = manifest_path(scale, mode)
            manifest = json.loads(manifest_file.read_text())
            entry, = (row for row in suite["entries"]
                      if row["scale"] == scale and row["mode"] == mode)
            if (sha(manifest_file) != entry["sha256"] or manifest["status"] != STATUS or
                    manifest["adapter_scale"] != scale or manifest["mode"] != mode or
                    manifest["parent_v5_manifest_sha256"] != sha(PARENT) or
                    manifest["v7_config_sha256"] != sha(CONFIG) or
                    (mode == "noaux" and (manifest["config"]["lambda_rho"] != 0 or
                                           manifest["config"]["lambda_pi"] != 0))):
                raise ValueError(f"V7 manifest differs: {scale}/{mode}")
            for seed in config["seeds"]:
                folder = TRAINING / str(scale).replace(".", "p") / mode / str(seed)
                checkpoint = folder / "checkpoint.pt"
                metrics = json.loads((folder / "metrics.json").read_text())
                if (metrics["manifest_sha256"] != sha(manifest_file) or
                        metrics["checkpoint_sha256"] != sha(checkpoint) or
                        metrics["test_or_holdout_used_for_selection"] or
                        metrics["trainable_parameters"] != 406917):
                    raise ValueError(f"V7 checkpoint differs: {scale}/{mode}/{seed}")
                model = network_at(scale, mode, seed, raw, projector)
                initial, = (job for job in manifest["jobs"] if job["seed"] == seed)
                if state_sha(model.backbone.state_dict()) != initial["initial_backbone_sha256"]:
                    raise ValueError(f"V7 backbone initialization differs: {scale}/{mode}/{seed}")
                model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                                 weights_only=False)["state_dict"], strict=True)
                model.float().eval()
                with torch.no_grad():
                    value = float(np.mean([((model(xv[i:i+256]) - yv[i:i+256])
                                            .square().mean().item())
                                           for i in range(0, len(xv), 256)]))
                if abs(value - metrics["best_validation_mse"]) > 2e-8:
                    raise ValueError(f"V7 validation replay failed: {scale}/{mode}/{seed}")
                rows.append({"scale": scale, "mode": mode, "seed": seed,
                             "validation_mse": value, "best_epoch": metrics["best_epoch"],
                             "checkpoint_sha256": sha(checkpoint)})
    if len(rows) != 24:
        raise ValueError("incomplete V7 validation matrix")
    report = {"status": "PASS_E06_IEEE_SOFTPLUS_SCALE_GRID_V7_VALIDATION_REPLAY_HOLDOUT_UNREAD",
              "jobs": len(rows), "rows": rows, "test_or_holdout_used_for_selection": False,
              "source_hashes": {"suite": sha(SUITE), "holdout_lock": sha(HOLDOUT),
                                "quality": sha(QUALITY), "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.out.resolve())
    print(json.dumps({"status": report["status"], "jobs": report["jobs"]}, indent=2))


if __name__ == "__main__":
    main()
