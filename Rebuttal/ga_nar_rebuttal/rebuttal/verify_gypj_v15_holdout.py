"""Independently replay V15 revised-candidate/operator holdout vectors."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_e06_deeponet_h7 import sha
from rebuttal.run_e06_v10_discrete_deeponet import DiscreteDeepONet


def verify(root: Path, output: Path) -> dict:
    config_path = root / "configs/gypj_v15_v14_operator_holdout_v1.json"
    manifest_path = root / "configs/gypj_v15_v14_operator_holdout_locked_v1.json"
    config = json.loads(config_path.read_text()); manifest = json.loads(manifest_path.read_text())
    folder = root / config["output"]
    quality_path, labels_path, evaluation_path = folder / "label_quality.json", folder / "labels.npz", folder / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text())
    if (evaluation["status"] != "GYPJ_V15_V14_REVISED_VS_DEEPONET_HOLDOUT_EVALUATED" or
            evaluation["source_hashes"]["manifest"] != sha(manifest_path) or
            evaluation["source_hashes"]["labels"] != sha(labels_path) or
            evaluation["source_hashes"]["quality"] != sha(quality_path) or
            evaluation["test_used_for_training_or_selection"] or evaluation["paper_faithful_result"]):
        raise ValueError("V15 evaluation chain is incomplete")
    with np.load(root / config["source_dataset"], allow_pickle=False) as data:
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = data["retained_output_indices"].astype(int), data["removed_output_indices"].astype(int)
        fixed = data["fixed_output_values"]
    with np.load(labels_path, allow_pickle=False) as labels: q, z = labels["q"], labels["z"]
    with np.load(root / "rebuttal_runs/E06_GYPJ_V14_REVISED_TARGETS/geometry_targets.npz", allow_pickle=False) as targets: projector = targets["projector"]
    target = (z[:, retained] - z_mean) / z_scale; x = (q - q_mean) / q_scale
    system = make_system("ieee118_acpf"); checked = []
    dn_manifest = json.loads((root / "configs/e06_v10_discrete_deeponet_locked_v1.json").read_text())
    for seed in (0, 1, 2):
        v14_checkpoint = root / "rebuttal_runs/E06_GYPJ_V14_REVISED_CANDIDATE_V1" / str(seed) / "checkpoint.pt"
        v14 = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
        v14.load_state_dict(torch.load(v14_checkpoint, map_location="cpu", weights_only=True)["state_dict"]); v14.double().eval()
        dn_checkpoint = root / "rebuttal_runs/E06_V10_IEEE_DISCRETE_DEEPONET_V1" / str(seed) / "checkpoint.pt"
        dn = DiscreteDeepONet(dn_manifest["architecture"]["width"], dn_manifest["architecture"]["rank"])
        dn.load_state_dict(torch.load(dn_checkpoint, map_location="cpu", weights_only=True)["state_dict"]); dn.double().eval()
        for method, model, checkpoint in (("v14_revised_ganar", v14, v14_checkpoint), ("discrete_deeponet", dn, dn_checkpoint)):
            vector_path = folder / method / str(seed) / "predictions.npz"
            saved = next(row for row in evaluation["rows"] if row["method"] == method and row["seed"] == seed)
            if saved["vectors_sha256"] != sha(vector_path): raise ValueError(f"V15 vector hash changed: {method}/{seed}")
            with np.load(vector_path, allow_pickle=False) as vectors:
                prediction, physical, residual = vectors["prediction_std"], vectors["physical_prediction"], vectors["residual_per_sample"]
            if prediction.shape != target.shape or physical.shape != z.shape or residual.shape != (len(q),):
                raise ValueError(f"V15 vector shape invalid: {method}/{seed}")
            mse = float(np.mean((prediction - target) ** 2)); residual_mean = float(np.mean(residual))
            spots = (0, len(q)//2, len(q)-1)
            with torch.no_grad(): replay = model(torch.as_tensor(x[list(spots)], dtype=torch.float64)).numpy()
            replay_error = float(np.max(np.abs(replay - prediction[list(spots)])))
            physical_error = float(np.max(np.abs(physical[:, retained] - (prediction * z_scale + z_mean))))
            residual_error = max(abs(float(np.linalg.norm(system.residual(physical[i], q[i])) / math.sqrt(system.state_dimension)) - residual[i]) for i in spots)
            if replay_error > 2e-8 or physical_error > 1e-10 or residual_error > 1e-10 or abs(mse - saved["mse_std"]) > 1e-12 or abs(residual_mean - saved["physical_residual_mean"]) > 1e-12:
                raise ValueError(f"V15 replay mismatch: {method}/{seed}")
            checked.append({"method": method, "seed": seed, "mse_std": mse, "physical_residual_mean": residual_mean, "max_prediction_spot_error": replay_error, "max_residual_spot_error": residual_error})
    report = {"status": "PASS_GYPJ_V15_V14_OPERATOR_HOLDOUT_REPLAY", "jobs": len(checked), "holdout_count": len(q), "rows": checked, "max_prediction_spot_error": max(r["max_prediction_spot_error"] for r in checked), "max_residual_spot_error": max(r["max_residual_spot_error"] for r in checked), "test_used_for_training_or_selection": False, "paper_faithful_result": False, "geometry_gate_certified": False, "source_hashes": {"config": sha(config_path), "manifest": sha(manifest_path), "labels": sha(labels_path), "evaluation": sha(evaluation_path), "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(report, indent=2) + "\n"); return report


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--out", type=Path, required=True); args = parser.parse_args(); report = verify(args.root.resolve(), args.out.resolve()); print(json.dumps({k: report[k] for k in ("status", "jobs", "holdout_count", "max_prediction_spot_error", "max_residual_spot_error")}, indent=2))


if __name__ == "__main__": main()
