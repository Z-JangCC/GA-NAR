"""Replay V6 Softplus validation and choose scale without holdout access."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_ieee_softplus_scale_v6 import (
    CONFIG, ROOT, STATUS, SUITE, manifest_path, network, parent)
from rebuttal.run_e06_joint_operator import sha, state_sha, system_arrays


HOLDOUT = ROOT / "configs/gypj_e06_ieee_softplus_holdout_locked_v6.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_HOLDOUT_V6/label_quality.json"
V5_VALIDATION = ROOT / "audits/gypj_e06_ieee_activation_v5_training_verification.json"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SOFTPLUS_SCALE_V6"


def verify(output: Path):
    suite, config = json.loads(SUITE.read_text()), json.loads(CONFIG.read_text())
    holdout, quality = json.loads(HOLDOUT.read_text()), json.loads(QUALITY.read_text())
    v5 = json.loads(V5_VALIDATION.read_text())
    if (suite["status"] != "LOCKED_E06_IEEE_SOFTPLUS_SCALE_V6_BEFORE_TRAINING" or
            suite["config_sha256"] != sha(CONFIG) or
            suite["runner_sha256"] != sha(ROOT / "rebuttal/run_e06_ieee_softplus_scale_v6.py") or
            holdout["status"] != "LOCKED_IEEE_SOFTPLUS_SCALE_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(SUITE) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(QUALITY.with_name("labels.npz")) or
            any(quality["exact_input_overlaps"].values()) or
            v5["status"] != "PASS_E06_IEEE_ACTIVATION_V5_VALIDATION_REPLAY_HOLDOUT_UNREAD"):
        raise ValueError("Softplus V6 evidence chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    parent_manifest = json.loads(parent("physics").read_text())
    if (parent_manifest["source_hashes"]["dataset"] != sha(dataset) or
            parent_manifest["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("Softplus source changed")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    val = raw["val"].astype(int)
    xv, yv = torch.as_tensor(x[val]), torch.as_tensor(y[val])
    rows = []
    for entry in suite["entries"]:
        mode = entry["mode"]
        manifest_file = manifest_path(mode)
        manifest = json.loads(manifest_file.read_text())
        if (sha(manifest_file) != entry["sha256"] or manifest["status"] != STATUS or
                manifest["parent_v5_manifest_sha256"] != sha(parent(mode)) or
                manifest["adapter_scale"] != config["new_adapter_scale"] or
                manifest["config"]["epochs"] != config["epochs"] or
                (mode == "noaux" and
                 (manifest["config"]["lambda_rho"] != 0 or
                  manifest["config"]["lambda_pi"] != 0))):
            raise ValueError(f"Softplus manifest differs: {mode}")
        for seed in config["seeds"]:
            folder = TRAINING / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["manifest_sha256"] != sha(manifest_file) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"] or
                    metrics["trainable_parameters"] != 406917):
                raise ValueError(f"Softplus checkpoint differs: {mode}/{seed}")
            model = network(mode, seed, raw, projector, config["new_adapter_scale"])
            initial, = (job for job in manifest["jobs"] if job["seed"] == seed)
            if state_sha(model.backbone.state_dict()) != initial["initial_backbone_sha256"]:
                raise ValueError(f"Softplus backbone initialization differs: {mode}/{seed}")
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.float().eval()
            with torch.no_grad():
                value = float(np.mean([((model(xv[i:i+256]) - yv[i:i+256])
                                        .square().mean().item())
                                       for i in range(0, len(xv), 256)]))
            if abs(value - metrics["best_validation_mse"]) > 2e-8:
                raise ValueError(f"Softplus validation replay failed: {mode}/{seed}")
            rows.append({"mode": mode, "seed": seed, "validation_mse": value,
                         "best_epoch": metrics["best_epoch"],
                         "checkpoint_sha256": sha(checkpoint)})
    if len(rows) != 6:
        raise ValueError("incomplete Softplus scale validation matrix")
    old_physical = [row["validation_mse"] for row in v5["rows"]
                    if row["activation"] == "softplus" and row["mode"] == "physics"]
    if len(old_physical) != 3:
        raise ValueError("old Softplus validation matrix incomplete")
    means = {"0.01": statistics.mean(old_physical),
             "0.1": statistics.mean(row["validation_mse"] for row in rows
                                    if row["mode"] == "physics")}
    selected = min(means, key=means.get)
    report = {"status": "PASS_E06_IEEE_SOFTPLUS_V6_VALIDATION_REPLAY_HOLDOUT_UNREAD",
              "jobs": len(rows), "rows": rows,
              "physical_scale_validation_mse_mean": means,
              "validation_selected_scale": selected,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"suite": sha(SUITE), "holdout_lock": sha(HOLDOUT),
                                "quality": sha(QUALITY), "v5_validation": sha(V5_VALIDATION),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.out.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "jobs", "physical_scale_validation_mse_mean",
                       "validation_selected_scale")}, indent=2))


if __name__ == "__main__":
    main()
