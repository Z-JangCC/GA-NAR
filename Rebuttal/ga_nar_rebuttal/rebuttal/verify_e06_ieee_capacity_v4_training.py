"""Replay V4 validation scores and paired initialization before holdout evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.evaluate_e06_ieee_capacity_v4 import V3, V4, V4_TRAIN, network_mode
from rebuttal.run_e06_joint_operator import make_network, sha, state_sha, system_arrays


def verify(output: Path):
    manifest = json.loads(V4.read_text())
    if (manifest["status"] != "LOCKED_E06_IEEE_LOWLABEL_NO_AUX_CAPACITY_V4" or
            manifest["parent_v3_manifest_sha256"] != sha(V3) or
            manifest["source_hashes"]["indices"] !=
            json.loads(V3.read_text())["source_hashes"]["indices"]):
        raise ValueError("V4 prelock or V3 parent differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if (manifest["source_hashes"]["dataset"] != sha(dataset) or
            manifest["source_hashes"]["geometry"] != sha(geometry)):
        raise ValueError("training source differs")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    val = raw["val"].astype(int)
    xv, yv = torch.as_tensor(x[val]), torch.as_tensor(y[val])
    rows = []
    for seed in (0, 1, 2):
        initial, = (job for job in manifest["jobs"] if job["seed"] == seed)
        for mode in manifest["config"]["modes"]:
            folder = V4_TRAIN / mode / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["manifest_sha256"] != sha(V4) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"V4 checkpoint binding failed: {mode}/{seed}")
            network = make_network("ieee118_acpf", network_mode(mode), seed, raw, projector)
            if (state_sha(network.backbone.state_dict()) != initial["initial_backbone_sha256"] or
                    sum(p.numel() for p in network.modulator.parameters()) !=
                    initial["adapter_parameters"] or
                    metrics["trainable_parameters"] !=
                    initial["original_trainable_parameters"] + initial["adapter_parameters"]):
                raise ValueError(f"V4 paired initialization/capacity failed: {mode}/{seed}")
            network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                               weights_only=False)["state_dict"], strict=True)
            network.float().eval()
            with torch.no_grad():
                replay = float(np.mean([((network(xv[i:i+256]) - yv[i:i+256])
                                         .square().mean().item())
                                        for i in range(0, len(xv), 256)]))
            if abs(replay - metrics["best_validation_mse"]) > 2e-8:
                raise ValueError(f"V4 validation replay failed: {mode}/{seed}")
            rows.append({"seed": seed, "mode": mode,
                         "validation_mse": replay, "best_epoch": metrics["best_epoch"],
                         "checkpoint_sha256": sha(checkpoint)})
    report = {"status": "PASS_E06_IEEE_CAPACITY_V4_VALIDATION_REPLAY_HOLDOUT_UNREAD",
              "jobs": len(rows), "rows": rows, "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(V4), "parent": sha(V3),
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
