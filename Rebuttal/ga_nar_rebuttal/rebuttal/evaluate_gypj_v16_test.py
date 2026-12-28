"""Evaluate V16 exploratory candidates and H7 DeepONet on fixed test splits."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_e06_deeponet_h7 import PairedDeepONet


def evaluate(root: Path, system: str, output: Path) -> dict:
    source = Path(json.loads((root / "configs/gypj_v16_cross_system_exploratory.json").read_text())["source_root"])
    activation = "softplus" if system == "nonlinear_heat_fem" else "relu"
    with np.load(source / "data_store/processed" / system / "dataset.npz", allow_pickle=False) as data:
        q, z = data["q"], data["z"]; test = data["test"].astype(int); q_mean, q_scale = data["q_mean"], data["q_scale"]; z_mean, z_scale = data["z_mean"], data["z_scale"]
    with np.load(source / "data_store/geometry" / system / "geometry.npz", allow_pickle=False) as geometry: centers = geometry["centers"]
    meta = json.loads((source / "data_store/geometry" / system / "geometry.json").read_text()); projector = np.asarray(meta["projector"], float)
    x = (q - q_mean) / q_scale; target = (z[test] - z_mean) / z_scale
    if system == "nonlinear_heat_fem":
        from ganar_lw_independent.physics_torch import HeatFEMTorchResidual
        physics = HeatFEMTorchResidual(z_mean, z_scale)
    else:
        from ganar_lw_independent.physics_torch_kuramoto import KuramotoTorchResidual
        physics = KuramotoTorchResidual(z_mean, z_scale)
    rows = []
    h7_manifest = json.loads((root / "configs/e06_deeponet_h7_locked_v2.json").read_text())
    h7_job = next(job for job in h7_manifest["jobs"] if job["system"] == system and job["seed"] == 0)
    for seed in (0, 1, 2):
        candidate = root / "rebuttal_runs/E06_GYPJ_V16_CROSS_SYSTEM_V1" / system / str(seed) / "checkpoint.pt"
        payload = torch.load(candidate, map_location="cpu", weights_only=True)
        model = PaperFaithfulGANR(x.shape[1], z.shape[1], projector, activation, adapter_scale=.01); model.load_state_dict(payload["state_dict"]); model.double().eval()
        dn_job = next(job for job in h7_manifest["jobs"] if job["system"] == system and job["seed"] == seed)
        dn = PairedDeepONet(x.shape[1], z.shape[1], activation, dn_job["width"], dn_job["rank"])
        dn.load_state_dict(torch.load(root / "rebuttal_runs/E06_DEEPONET_H7_V2" / system / "deeponet" / str(seed) / "checkpoint.pt", map_location="cpu", weights_only=True)["state_dict"]); dn.double().eval()
        for method, net in (("v16_layerwise", model), ("h7_deeponet", dn)):
            with torch.no_grad(): prediction = np.concatenate([net(torch.as_tensor(part, dtype=torch.float64)).numpy() for part in np.array_split(x[test], max(1, math.ceil(len(test) / 256)))])
            physical = prediction * z_scale + z_mean; residual = physics(torch.as_tensor(prediction, dtype=torch.float64), torch.as_tensor(q[test], dtype=torch.float64)).detach().numpy()
            residual_mean = float(np.mean(np.linalg.norm(residual, axis=1) / math.sqrt(residual.shape[1])))
            rows.append({"method": method, "seed": seed, "mse_std": float(np.mean((prediction - target) ** 2)), "physical_residual_mean": residual_mean})
    summaries = {}
    for method in ("v16_layerwise", "h7_deeponet"):
        group = [r for r in rows if r["method"] == method]; summaries[method] = {"mse_mean": float(np.mean([r["mse_std"] for r in group])), "mse_sample_sd": float(np.std([r["mse_std"] for r in group], ddof=1)), "residual_mean": float(np.mean([r["physical_residual_mean"] for r in group])), "residual_sample_sd": float(np.std([r["physical_residual_mean"] for r in group], ddof=1))}
    report = {"status": "GYPJ_V16_CROSS_SYSTEM_TEST_EVALUATED_EXPLORATORY", "system": system, "rows": rows, "summaries": summaries, "test_used_for_selection": False, "paper_faithful_result": False, "geometry_gate_certified": False}
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(report, indent=2) + "\n"); return report


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--system", choices=("kuramoto64", "nonlinear_heat_fem"), required=True); parser.add_argument("--out", type=Path, required=True); args = parser.parse_args(); print(json.dumps(evaluate(args.root.resolve(), args.system, args.out.resolve()), indent=2))


if __name__ == "__main__": main()
