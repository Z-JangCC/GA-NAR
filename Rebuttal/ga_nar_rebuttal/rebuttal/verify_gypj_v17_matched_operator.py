"""Independently replay V17 parameter-matched DeepONet controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.data import load_independent_dataset
from rebuttal.run_e06_deeponet_h7 import PairedDeepONet, sha
from ganar_lw_independent.physics_torch import HeatFEMTorchResidual
from ganar_lw_independent.physics_torch_kuramoto import KuramotoTorchResidual


def verify(root: Path, output: Path) -> dict:
    config_path = root / "configs/gypj_v17_matched_operator_exploratory.json"
    manifest_path = root / "configs/gypj_v17_matched_operator_exploratory_locked_v1.json"
    config, manifest = json.loads(config_path.read_text()), json.loads(manifest_path.read_text())
    source = Path(config["source_root"])
    rows = []
    for system, spec in config["systems"].items():
        data = load_independent_dataset(system, source)
        raw = np.load(source / "data_store/processed" / system / "dataset.npz", allow_pickle=False)
        z_mean, z_scale = raw["z_mean"], raw["z_scale"]
        activation = spec["activation"]
        architecture = manifest["architectures"][system]
        raw_z = np.load(source / "data_store/processed" / system / "dataset.npz", allow_pickle=False)
        physics = HeatFEMTorchResidual(z_mean, z_scale) if system == "nonlinear_heat_fem" else KuramotoTorchResidual(z_mean, z_scale)
        for seed in config["seeds"]:
            folder = root / "rebuttal_runs/E06_GYPJ_V17_MATCHED_OPERATOR_V1" / system / str(seed)
            metrics_path, checkpoint_path, vectors_path = folder / "metrics.json", folder / "checkpoint.pt", folder / "predictions_test.npz"
            metrics = json.loads(metrics_path.read_text())
            warm = source / "ganar_lw_independent/results" / system / f"pm_{activation}" / str(seed) / "checkpoint.pt"
            if (metrics["status"] != "GYPJ_V17_PARAMETER_MATCHED_OPERATOR_EXPLORATORY_TRAINED" or
                    metrics["manifest_sha256"] != sha(manifest_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                    metrics["vectors_sha256"] != sha(vectors_path) or
                    metrics["test_used_for_selection"] or metrics["paper_faithful_result"]):
                raise ValueError(f"V17 artifact metadata mismatch: {system}/{seed}")
            model = PairedDeepONet(data.x.shape[1], data.y.shape[1], activation,
                                   architecture["width"], architecture["rank"])
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            model.load_state_dict(payload["state_dict"], strict=True)
            warm_state = torch.load(warm, map_location="cpu", weights_only=False)["state_dict"]
            state = payload["state_dict"]
            if not all(torch.equal(state["anchor." + key], value.to(state["anchor." + key].dtype)) for key, value in warm_state.items()):
                raise ValueError(f"V17 paired anchor changed: {system}/{seed}")
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if trainable != architecture["trainable_parameters"]:
                raise ValueError(f"V17 trainable count changed: {system}/{seed}")
            model.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([model(torch.as_tensor(part, dtype=torch.float64)).numpy() for part in np.array_split(data.x[data.test], max(1, math.ceil(len(data.test) / 256)))])
            with np.load(vectors_path, allow_pickle=False) as vectors:
                saved_index = vectors["test_index"]
                saved_prediction, saved_physical, saved_residual = vectors["prediction_std"], vectors["physical_prediction"], vectors["residual_per_sample"]
            if (not np.array_equal(saved_index, data.test) or
                    np.max(np.abs(prediction - saved_prediction)) > 2e-8):
                raise ValueError(f"V17 prediction replay failed: {system}/{seed}")
            physical = prediction * z_scale + z_mean
            with torch.no_grad():
                residual_torch = physics(torch.as_tensor(prediction, dtype=torch.float64), torch.as_tensor(raw["q"][data.test], dtype=torch.float64)).detach().cpu().numpy()
            residual = np.linalg.norm(residual_torch, axis=1) / math.sqrt(residual_torch.shape[1])
            if (np.max(np.abs(physical - saved_physical)) > 1e-10 or
                    np.max(np.abs(residual - saved_residual)) > 2e-10):
                raise ValueError(f"V17 physical residual replay failed: {system}/{seed}")
            mse = float(np.mean((prediction - data.y[data.test]) ** 2)); residual_mean = float(np.mean(residual))
            if abs(mse - metrics["mse_std"]) > 1e-12 or abs(residual_mean - metrics["physical_residual_mean"]) > 2e-7:
                raise ValueError(f"V17 saved metric mismatch: {system}/{seed}")
            rows.append({"system": system, "seed": seed, "mse_std": mse, "physical_residual_mean": residual_mean, "trainable_parameters": trainable, "relative_parameter_gap": architecture["relative_parameter_gap"], "checkpoint_sha256": sha(checkpoint_path), "vectors_sha256": sha(vectors_path)})
    summary = {}
    for system in config["systems"]:
        group = [row for row in rows if row["system"] == system]
        summary[system] = {"mse_mean": float(np.mean([r["mse_std"] for r in group])), "mse_sample_sd": float(np.std([r["mse_std"] for r in group], ddof=1)), "residual_mean": float(np.mean([r["physical_residual_mean"] for r in group])), "residual_sample_sd": float(np.std([r["physical_residual_mean"] for r in group], ddof=1)), "max_relative_parameter_gap": max(r["relative_parameter_gap"] for r in group)}
    report = {"status": "PASS_GYPJ_V17_PARAMETER_MATCHED_OPERATOR_REPLAY", "jobs": len(rows), "rows": rows, "summaries": summary, "test_used_for_selection": False, "paper_faithful_result": False, "geometry_gate_certified": False, "source_hashes": {"config": sha(config_path), "manifest": sha(manifest_path), "runner": sha(root / "rebuttal/run_gypj_v17_matched_operator.py"), "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(report, indent=2) + "\n"); return report


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--out", type=Path, required=True); args = parser.parse_args(); report = verify(args.root.resolve(), args.out.resolve()); print(json.dumps({"status": report["status"], "jobs": report["jobs"], "summaries": report["summaries"]}, indent=2))


if __name__ == "__main__": main()
