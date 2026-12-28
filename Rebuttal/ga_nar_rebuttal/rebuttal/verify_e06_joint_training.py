"""Replay validation-selected joint operator checkpoints without test access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_joint_operator import (
    ROOT, MODES, SEEDS, SYSTEMS, make_network, sha, state_sha, system_arrays)


def verify(system: str, manifest_path: Path, training: Path, output: Path):
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "LOCKED_E06_JOINT_SAME_BACKBONE_OPERATOR_MATRIX":
        raise ValueError("joint training lock is incomplete")
    raw, _, _, _, projector, dataset, geometry, meta = system_arrays(system)
    if (manifest["source_hashes"][f"{system}:dataset"] != sha(dataset) or
            manifest["source_hashes"][f"{system}:geometry"] != sha(geometry)):
        raise ValueError("data or geometry changed since lock")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    val = raw["val"].astype(int)
    xv = torch.as_tensor(x[val], dtype=torch.float32)
    yv = torch.as_tensor(y[val], dtype=torch.float32)
    rows = []
    for seed in SEEDS:
        job, = (row for row in manifest["jobs"]
                if row["system"] == system and row["seed"] == seed)
        base_initial = make_network(system, "original", seed, raw, projector)
        if state_sha(base_initial.state_dict()) != job["initial_backbone_state_sha256"]:
            raise ValueError("initial operator source changed")
        for mode in MODES:
            path = training / system / mode / str(seed)
            metrics = json.loads((path / "metrics.json").read_text())
            checkpoint = path / "checkpoint.pt"
            if (metrics["status"] != "E06_JOINT_OPERATOR_TRAINED_HOLDOUT_UNREAD_EXPLORATORY" or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["manifest_sha256"] != sha(manifest_path) or
                    metrics["test_or_holdout_used_for_selection"] or
                    metrics["initial_backbone_state_sha256"] != job["initial_backbone_state_sha256"]):
                raise ValueError(f"joint checkpoint metadata differs: {system}/{mode}/{seed}")
            network = make_network(system, mode, seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                               weights_only=False)["state_dict"], strict=True)
            network.float().eval()
            with torch.no_grad():
                mse = float(np.mean([((network(xv[start:start+256])
                                      - yv[start:start+256]).square().mean().item())
                                     for start in range(0, len(xv), 256)]))
            if abs(mse - metrics["best_validation_mse"]) > 2e-8:
                raise ValueError(f"validation replay differs: {system}/{mode}/{seed}")
            count = sum(p.numel() * (2 if p.is_complex() else 1)
                        for p in network.parameters() if p.requires_grad)
            if count != metrics["trainable_parameters"]:
                raise ValueError("trainable count changed")
            rows.append({"system": system, "seed": seed, "mode": mode,
                         "validation_mse_replayed": mse,
                         "best_epoch": metrics["best_epoch"],
                         "trainable_parameters": count,
                         "checkpoint_sha256": sha(checkpoint),
                         "training_metrics_sha256": sha(path / "metrics.json")})
    if len(rows) != 9:
        raise ValueError("joint training cohort is incomplete")
    for seed in SEEDS:
        paired = [row for row in rows if row["seed"] == seed and row["mode"] != "original"]
        if paired[0]["trainable_parameters"] != paired[1]["trainable_parameters"]:
            raise ValueError("physical/generic trainable capacities differ")
    report = {"status": "PASS_E06_JOINT_OPERATOR_VALIDATION_REPLAY_HOLDOUT_UNREAD",
              "system": system, "jobs": len(rows), "rows": rows,
              "paired_initial_backbone_exact": True,
              "physical_generic_capacity_equal": True,
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "source_hashes": {"manifest": sha(manifest_path),
                                "dataset": sha(dataset),
                                "geometry": sha(geometry),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.system, args.manifest.resolve(),
                    args.training.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "system": report["system"],
                      "jobs": report["jobs"]}, indent=2))


if __name__ == "__main__":
    main()
