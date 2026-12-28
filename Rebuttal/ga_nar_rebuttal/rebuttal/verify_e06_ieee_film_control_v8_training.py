"""Replay the three FiLM validation checkpoints before holdout evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_ieee_film_control_v8 import (
    CONFIG, INDICES, MANIFEST, PARENT, ROOT, STATUS, make_film)
from rebuttal.run_e06_joint_operator import sha, state_sha, system_arrays


TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FILM_CONTROL_V8"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_film_holdout_locked_v8.json"
QUALITY = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_FILM_HOLDOUT_V8/label_quality.json"


def verify(output: Path):
    manifest = json.loads(MANIFEST.read_text())
    holdout, quality = json.loads(HOLDOUT.read_text()), json.loads(QUALITY.read_text())
    if (manifest["status"] != STATUS or manifest["source_hashes"]["config"] != sha(CONFIG) or
            manifest["parent_v5_manifest_sha256"] != sha(PARENT) or
            manifest["v8_runner_sha256"] != sha(ROOT / "rebuttal/run_e06_ieee_film_control_v8.py") or
            manifest["film_wrapper_sha256"] != sha(ROOT / "rebuttal/operator_backbone_film.py") or
            manifest["source_hashes"]["indices"] != sha(INDICES) or
            holdout["status"] != "LOCKED_IEEE_FILM_CONTROL_HOLDOUT_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(QUALITY.with_name("labels.npz")) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("FiLM training/holdout lock differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    parent = json.loads(PARENT.read_text())
    if parent["source_hashes"]["dataset"] != sha(dataset) or parent["source_hashes"]["geometry"] != sha(geometry):
        raise ValueError("FiLM source changed")
    x = ((raw["q"] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    val = raw["val"].astype(int)
    xv, yv = torch.as_tensor(x[val]), torch.as_tensor(y[val])
    rows = []
    for seed in (0, 1, 2):
        folder = TRAINING / "film" / str(seed)
        checkpoint = folder / "checkpoint.pt"
        metrics = json.loads((folder / "metrics.json").read_text())
        if (metrics["manifest_sha256"] != sha(MANIFEST) or metrics["checkpoint_sha256"] != sha(checkpoint) or
                metrics["test_or_holdout_used_for_selection"] or metrics["trainable_parameters"] != 407004):
            raise ValueError(f"FiLM checkpoint binding failed: {seed}")
        model = make_film(seed, raw)
        initial, = (job for job in manifest["jobs"] if job["seed"] == seed)
        if state_sha(model.backbone.state_dict()) != initial["initial_backbone_sha256"]:
            raise ValueError(f"FiLM initial backbone differs: {seed}")
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        model.float().eval()
        with torch.no_grad():
            value = float(np.mean([((model(xv[i:i+256]) - yv[i:i+256]).square().mean().item())
                                   for i in range(0, len(xv), 256)]))
        if abs(value - metrics["best_validation_mse"]) > 2e-8:
            raise ValueError(f"FiLM validation replay failed: {seed}")
        rows.append({"seed": seed, "validation_mse": value, "best_epoch": metrics["best_epoch"],
                     "checkpoint_sha256": sha(checkpoint)})
    report = {"status": "PASS_E06_IEEE_FILM_V8_VALIDATION_REPLAY_HOLDOUT_UNREAD",
              "jobs": len(rows), "rows": rows, "test_or_holdout_used_for_selection": False,
              "source_hashes": {"manifest": sha(MANIFEST), "holdout": sha(HOLDOUT),
                                "quality": sha(QUALITY), "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); report = verify(args.out.resolve())
    print(json.dumps({"status": report["status"], "jobs": report["jobs"]}, indent=2))


if __name__ == "__main__":
    main()
