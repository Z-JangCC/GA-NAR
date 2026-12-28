"""Replay every activation-sweep validation checkpoint before test evaluation."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_ieee_activation_sweep_v5 import (
    CONFIG, PARENT, ROOT, STATUS, make_variant)
from rebuttal.run_e06_joint_operator import sha, state_sha, system_arrays


SUITE = ROOT / "configs/gypj_e06_ieee_activation_sweep_locked_v5.json"
V4 = ROOT / "configs/gypj_e06_ieee_capacity_controls_locked_v4.json"
V4_VALIDATION = ROOT / "audits/gypj_e06_ieee_capacity_v4_training_verification.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_activation_holdout_locked_v5.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_HOLDOUT_V5/label_quality.json"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ACTIVATION_SWEEP_V5"


def verify(output: Path):
    suite = json.loads(SUITE.read_text())
    config = json.loads(CONFIG.read_text())
    parent = json.loads(PARENT.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    quality = json.loads(QUALITY.read_text())
    if (suite["status"] != "LOCKED_E06_IEEE_ACTIVATION_SWEEP_V5_BEFORE_TRAINING" or
            suite["config_sha256"] != sha(CONFIG) or
            suite["parent_v3_manifest_sha256"] != sha(PARENT) or
            suite["reused_gelu"]["v3_manifest_sha256"] != sha(PARENT) or
            suite["reused_gelu"]["v4_manifest_sha256"] != sha(V4) or
            suite["runner_sha256"] != sha(ROOT / "rebuttal/run_e06_ieee_activation_sweep_v5.py") or
            holdout["status"] != "LOCKED_IEEE_ACTIVATION_SWEEP_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(SUITE) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(QUALITY.with_name("labels.npz")) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("activation and holdout locks differ")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (parent["source_hashes"]["dataset"] != sha(dataset) or
            parent["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("source dataset or geometry changed")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    val = raw["val"].astype(int)
    xv, yv = torch.as_tensor(x[val]), torch.as_tensor(y[val])
    rows = []
    for entry in suite["entries"]:
        activation, mode = entry["activation"], entry["mode"]
        manifest_path = ROOT / entry["path"]
        manifest = json.loads(manifest_path.read_text())
        if (sha(manifest_path) != entry["sha256"] or
                manifest["status"] != STATUS or
                manifest["activation"] != activation or manifest["mode"] != mode or
                manifest["parent_v3_manifest_sha256"] != sha(PARENT) or
                manifest["source_hashes"]["indices"] != parent["source_hashes"]["indices"] or
                manifest["config"]["epochs"] != config["epochs"] or
                (mode == "noaux" and
                 (manifest["config"]["lambda_rho"] != 0 or
                  manifest["config"]["lambda_pi"] != 0))):
            raise ValueError(f"activation manifest differs: {activation}/{mode}")
        for seed in config["seeds"]:
            folder = TRAINING / activation / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["status"] != "E06_IEEE_LOWLABEL_JOINT_OPERATOR_TRAINED_HOLDOUT_UNREAD" or
                    metrics["manifest_sha256"] != sha(manifest_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"] or
                    metrics["supervised_train_count"] != 2000):
                raise ValueError(f"checkpoint binding failed: {activation}/{mode}/{seed}")
            model = make_variant(activation, mode, seed, raw, projector)
            initial = model if mode == "original" else model.backbone
            parent_job, = (job for job in parent["jobs"] if job["seed"] == seed)
            expected_count = (parent_job["original_trainable_parameters"] +
                              (0 if mode == "original" else parent_job["adapter_parameters"]))
            if (state_sha(initial.state_dict()) != parent_job["initial_backbone_sha256"] or
                    metrics["trainable_parameters"] != expected_count):
                raise ValueError(f"initial backbone/capacity differs: {activation}/{mode}/{seed}")
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.float().eval()
            with torch.no_grad():
                value = float(np.mean([((model(xv[i:i+256]) - yv[i:i+256])
                                        .square().mean().item())
                                       for i in range(0, len(xv), 256)]))
            if abs(value - metrics["best_validation_mse"]) > 2e-8:
                raise ValueError(f"validation replay failed: {activation}/{mode}/{seed}")
            rows.append({"activation": activation, "mode": mode, "seed": seed,
                         "validation_mse": value, "best_epoch": metrics["best_epoch"],
                         "trainable_parameters": expected_count,
                         "checkpoint_sha256": sha(checkpoint)})
    if len(rows) != 27:
        raise ValueError("incomplete activation validation matrix")
    gelu_validation = json.loads((ROOT / "audits/gypj_e06_ieee_lowlabel_v3_training_verification.json").read_text())
    gelu_noaux_validation = json.loads(V4_VALIDATION.read_text())
    if (gelu_validation["status"] != "PASS_E06_IEEE_LOWLABEL_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            gelu_validation["source_hashes"]["manifest"] != sha(PARENT) or
            gelu_noaux_validation["status"] != "PASS_E06_IEEE_CAPACITY_V4_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            gelu_noaux_validation["source_hashes"]["manifest"] != sha(V4)):
        raise ValueError("reused GELU validation audit differs")
    activation_means = {activation: statistics.mean(
        row["validation_mse"] for row in rows
        if row["activation"] == activation and row["mode"] == "original")
        for activation in config["activations"]}
    activation_means["gelu"] = statistics.mean(
        row["validation_mse"] for row in gelu_validation["rows"] if row["mode"] == "original")
    selected = min(activation_means, key=activation_means.get)
    report = {"status": "PASS_E06_IEEE_ACTIVATION_V5_VALIDATION_REPLAY_HOLDOUT_UNREAD",
              "jobs": len(rows), "rows": rows,
              "original_activation_validation_mse_mean": activation_means,
              "validation_selected_original_activation": selected,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"suite": sha(SUITE), "holdout_lock": sha(HOLDOUT),
                                "quality": sha(QUALITY), "gelu_validation": sha(
                                    ROOT / "audits/gypj_e06_ieee_lowlabel_v3_training_verification.json"),
                                "gelu_noaux_validation": sha(V4_VALIDATION),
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
                      ("status", "jobs", "original_activation_validation_mse_mean",
                       "validation_selected_original_activation")}, indent=2))


if __name__ == "__main__":
    main()
