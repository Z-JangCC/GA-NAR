"""Validation-only checkpoint replay for the three locked low-label cohorts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, state_sha, system_arrays


def indices_path(status: str) -> Path:
    return (ROOT / "configs/gypj_e06_ieee_lowlabel_center_indices_v3.npz"
            if status == "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" else
            ROOT / "configs/gypj_e06_ieee_lowlabel_indices_v1.npz")


def verify(manifest_path: Path, training: Path, output: Path):
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] not in (
            "LOCKED_E06_IEEE_LOWLABEL_SAME_BACKBONE_MATRIX",
            "LOCKED_E06_IEEE_LOWLABEL_STEP_MATCHED_V2",
            "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3"):
        raise ValueError("unknown low-label protocol")
    indices = indices_path(manifest["status"])
    if manifest["source_hashes"]["indices"] != sha(indices):
        raise ValueError("train subset changed")
    raw, centers, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (manifest["source_hashes"]["dataset"] != sha(dataset) or
            manifest["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("dataset or geometry changed")
    with np.load(indices, allow_pickle=False) as saved:
        subset = saved["train_indices"].astype(int)
    if (len(subset) != manifest["config"]["supervised_train_count"] or
            not np.isin(subset, raw["train"]).all()):
        raise ValueError("invalid supervised subset")
    if manifest["status"] == "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3":
        with np.load(geometry, allow_pickle=False) as target:
            centers_ids = target["center_indices"].astype(int)
        if not np.isin(centers_ids, subset).all():
            raise ValueError("V3 fails center-inclusion contract")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    val = raw["val"].astype(int)
    xv, yv = torch.as_tensor(x[val]), torch.as_tensor(y[val])
    rows = []
    for seed in manifest["config"]["seeds"]:
        initial, = (row for row in manifest["jobs"] if row["seed"] == seed)
        for mode in manifest["config"]["modes"]:
            folder = training / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics_path = folder / "metrics.json"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["status"] != "E06_IEEE_LOWLABEL_JOINT_OPERATOR_TRAINED_HOLDOUT_UNREAD" or
                    metrics["manifest_sha256"] != sha(manifest_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"low-label checkpoint binding failed: {mode}/{seed}")
            network = make_network("ieee118_acpf", mode, seed, raw, projector)
            base = network if mode == "original" else network.backbone
            if state_sha(base.state_dict()) != initial["initial_backbone_sha256"]:
                raise ValueError("low-label initial backbone differs")
            network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                               weights_only=False)["state_dict"], strict=True)
            network.float().eval()
            with torch.no_grad():
                val_mse = float(np.mean([((network(xv[i:i+256]) - yv[i:i+256])
                                         .square().mean().item())
                                        for i in range(0, len(xv), 256)]))
            if abs(val_mse - metrics["best_validation_mse"]) > 2e-8:
                raise ValueError(f"low-label validation replay differs: {mode}/{seed}")
            rows.append({"mode": mode, "seed": seed, "validation_mse": val_mse,
                         "best_epoch": metrics["best_epoch"],
                         "checkpoint_sha256": sha(checkpoint),
                         "metrics_sha256": sha(metrics_path)})
    report = {"status": "PASS_E06_IEEE_LOWLABEL_VALIDATION_REPLAY_HOLDOUT_UNREAD",
              "training_protocol": manifest["status"],
              "jobs": len(rows), "supervised_train_count": len(subset),
              "geometry_centers_in_supervised_subset": (1024 if manifest.get("all_geometry_centers_supervised") else None),
              "rows": rows, "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(manifest_path),
                                "indices": sha(indices),
                                "dataset": sha(dataset),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.manifest.resolve(), args.training.resolve(), args.out.resolve())
    print(json.dumps({key: report[key] for key in
                      ("status", "training_protocol", "jobs")}, indent=2))


if __name__ == "__main__":
    main()
