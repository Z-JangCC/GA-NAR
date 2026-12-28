"""Validation-only gain sweep around physical train-center descriptor means."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.run_lrkz_equal_search_v65 import source_paths


GAINS = (0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0)


def run(workspace: Path, root: Path, oracle: Path, output: Path, system: str,
        seed: int) -> dict:
    config = json.loads((root / "configs/lrkz_exact_trace_training_v99.json").read_text())
    local = json.loads((root / "configs/local_oracle_validation_v1.json").read_text())
    activation = local["activation_by_system"][system]
    source = json.loads((root / config["source_training_data_protocol"]).read_text())
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    with np.load(dataset_path, allow_pickle=False) as data:
        norm = {key: data[key] for key in data.files if key in {
            "z_mean", "z_scale", "retained_output_indices", "removed_output_indices",
            "fixed_output_values", "original_output_dimension"}}
    with np.load(root / config["target_root"] / system / "targets.npz", allow_pickle=False) as bank:
        projector = bank["projectors"][0]
        n = len(bank["rho"])
        split = np.random.default_rng(config["geometry_split_seed"] + seed).permutation(n)
        train = split[:int(config["geometry_center_train_fraction"]*n)]
        rho_mean = float(bank["rho"][train].mean())
        pi_mean = bank["pi"][0, train].mean(axis=0)
    with np.load(oracle / system / "targets.npz", allow_pickle=False) as target:
        x, y, q = target["x"], target["y"], target["q"]
        rho, pi = target["rho"], target["pi"]
    model = CalibratedGANR(x.shape[1], y.shape[1], projector, activation,
                           adapter_scale=config["stage_b"]["adapter_scale"],
                           allocation_temperature=1.0)
    path = (root / "rebuttal_runs/LRKZ_EXACT_TRACE_TRAIN_V99" / system /
            activation / "physics_true" / str(seed) / "checkpoint.pt")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    model = model.double().eval()
    xt = torch.as_tensor(x, dtype=torch.float64)
    physics = make_system(system)
    rows = []
    with torch.no_grad():
        for gain in GAINS:
            rho_used = np.clip(rho_mean+gain*(rho-rho_mean), 1e-6, 1-1e-6)
            pi0 = np.clip(pi_mean[0]+gain*(pi[:,0]-pi_mean[0]), 1e-6, 1-1e-6)
            pi_used = np.stack((pi0, 1-pi0), axis=1)
            prediction = model(xt, controls={
                "rho":torch.as_tensor(rho_used,dtype=torch.float64),
                "pi":torch.as_tensor(pi_used,dtype=torch.float64)}).numpy()
            physical = prediction*norm["z_scale"]+norm["z_mean"]
            if system == "ieee118_acpf":
                full = np.empty((len(q),int(norm["original_output_dimension"])))
                full[:,norm["retained_output_indices"].astype(int)] = physical
                full[:,norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
                physical = full
            residual = np.asarray([np.linalg.norm(physics.residual(state,param)) /
                                   math.sqrt(physics.state_dimension)
                                   for state,param in zip(physical,q)])
            rows.append({"gain":gain,"mse":float(np.mean((prediction-y)**2)),
                         "residual_mean":float(residual.mean()),
                         "rho_used_sd":float(rho_used.std()),
                         "pi_used_sd":float(pi0.std())})
    out = output / system / activation / str(seed)
    out.mkdir(parents=True, exist_ok=False)
    result = {"system":system,"activation":activation,"seed":seed,
              "validation_only":True,"gain_grid":list(GAINS),"rows":rows}
    (out / "metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main() -> None:
    p=argparse.ArgumentParser()
    for name in ("workspace","root","oracle","out"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--system",required=True)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    result=run(a.workspace.resolve(),a.root.resolve(),a.oracle.resolve(),
               a.out.resolve(),a.system,a.seed)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
