"""Train parameter-matched paired-anchor DeepONet controls for V16 systems."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.training.trainer import seed_everything, train_model
from ganar_lw_independent.physics_torch import HeatFEMTorchResidual
from ganar_lw_independent.physics_torch_kuramoto import KuramotoTorchResidual
from rebuttal.run_e06_deeponet_h7 import PairedDeepONet, select_architecture, sha


CONFIG = "configs/gypj_v17_matched_operator_exploratory.json"
STATUS = "GYPJ_V17_PARAMETER_MATCHED_OPERATOR_EXPLORATORY_TRAINED"


def prepare(root: Path, manifest_path: Path) -> dict:
    if manifest_path.exists(): raise FileExistsError(manifest_path)
    config = json.loads((root / CONFIG).read_text())
    source = Path(config["source_root"])
    architectures = {}
    hashes = {"config": sha(root / CONFIG), "runner": sha(Path(__file__))}
    for system, spec in config["systems"].items():
        data = load_independent_dataset(system, source)
        architectures[system] = select_architecture(data.x.shape[1], data.y.shape[1], spec["activation"], spec["target_trainable_parameters"])
        for rel in [f"data_store/processed/{system}/dataset.npz", f"data_store/geometry/{system}/geometry.npz"]:
            hashes[f"{system}:{rel}"] = sha(source / rel)
        for seed in config["seeds"]:
            hashes[f"{system}:pm:{seed}"] = sha(source / "ganar_lw_independent/results" / system / f"pm_{spec['activation']}" / str(seed) / "checkpoint.pt")
    manifest = {"status": "GYPJ_V17_PRELOCKED_PARAMETER_MATCHED_OPERATOR", "source_hashes": hashes,
                "architectures": architectures, "systems": config["systems"], "seeds": config["seeds"],
                "test_used_for_selection": False, "geometry_gate_certified": False,
                "paper_faithful_result": False, "claim_boundary": config["claim_boundary"]}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n"); return manifest


def train(root: Path, manifest_path: Path, output: Path, system: str, seed: int, device: str) -> dict:
    config = json.loads((root / CONFIG).read_text()); manifest = json.loads(manifest_path.read_text()); source = Path(config["source_root"])
    if system not in manifest["systems"] or seed not in manifest["seeds"]: raise ValueError("unregistered V17 job")
    spec = manifest["systems"][system]; activation = spec["activation"]
    warm = source / "ganar_lw_independent/results" / system / f"pm_{activation}" / str(seed) / "checkpoint.pt"
    if manifest["source_hashes"][f"{system}:pm:{seed}"] != sha(warm): raise ValueError("V17 PM source changed")
    output_dir = output / system / str(seed)
    if output_dir.exists(): raise FileExistsError(output_dir)
    data = load_independent_dataset(system, source)
    raw = np.load(source / "data_store/processed" / system / "dataset.npz")
    model = PairedDeepONet(data.x.shape[1], data.y.shape[1], activation, manifest["architectures"][system]["width"], manifest["architectures"][system]["rank"])
    model.anchor.load_state_dict(torch.load(warm, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    model.anchor_only = True
    for p in model.anchor.parameters(): p.requires_grad_(False)
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != manifest["architectures"][system]["trainable_parameters"]: raise ValueError("V17 capacity mismatch")
    seed_everything(seed); device_obj = torch.device(device); model = model.to(device_obj).float()
    if system == "nonlinear_heat_fem": physics = HeatFEMTorchResidual(raw["z_mean"], raw["z_scale"])
    else: physics = KuramotoTorchResidual(raw["z_mean"], raw["z_scale"])
    result = train_model(model, data.x[data.train], data.y[data.train], data.x[data.validation_outer], data.y[data.validation_outer], seed=seed, epochs=spec["epochs"], patience=config["patience"], batch_size=config["batch_size"], lr_max=config["learning_rate"], weight_decay=config["weight_decay"], device=device, order_namespace="formal_common", gradient_clip=1.0, q_train_physical=raw["q"][data.train], physics_residual_fn=physics, physics_weight=config.get("physics_weight", 0.0), validation_residual_fn=physics, validation_q_physical=raw["q"][data.validation_outer], validation_residual_weight=config.get("physics_weight", 0.0))
    model.double().eval(); predictions=[]
    with torch.no_grad():
        for part in np.array_split(data.x[data.test], max(1, math.ceil(len(data.test)/256))): predictions.append(model(torch.as_tensor(part,dtype=torch.float64,device=device_obj)).cpu().numpy())
    prediction=np.concatenate(predictions); mse=float(np.mean((prediction-data.y[data.test])**2))
    with np.load(source / "data_store/processed" / system / "dataset.npz", allow_pickle=False) as raw2:
        physical=prediction*raw2["z_scale"]+raw2["z_mean"]; qtest=raw2["q"][data.test]
    residual=physics(torch.as_tensor(prediction,dtype=torch.float64),torch.as_tensor(qtest,dtype=torch.float64)).detach().cpu().numpy(); residual_mean=float(np.mean(np.linalg.norm(residual,axis=1)/math.sqrt(residual.shape[1])))
    output_dir.mkdir(parents=True); checkpoint=output_dir/"checkpoint.pt"; vectors=output_dir/"predictions_test.npz"; torch.save({"state_dict":model.state_dict(),"system":system,"seed":seed,"status":STATUS},checkpoint); np.savez_compressed(vectors,test_index=data.test,prediction_std=prediction,physical_prediction=physical,residual_per_sample=np.linalg.norm(residual,axis=1)/math.sqrt(residual.shape[1]))
    metrics={"status":STATUS,"system":system,"activation":activation,"seed":seed,"mse_std":mse,"physical_residual_mean":residual_mean,"best_val":result.best_val,"best_epoch":result.best_epoch,"training_wall_sec":result.wall_time,"trainable_parameters":sum(p.numel() for p in model.parameters() if p.requires_grad),"reference_trainable_parameters":manifest["architectures"][system]["reference_trainable_parameters"],"relative_parameter_gap":manifest["architectures"][system]["relative_parameter_gap"],"test_used_for_selection":False,"paper_faithful_result":False,"geometry_gate_certified":False,"manifest_sha256":sha(manifest_path),"checkpoint_sha256":sha(checkpoint),"vectors_sha256":sha(vectors),"claim_boundary":manifest["claim_boundary"]}; (output_dir/"metrics.json").write_text(json.dumps(metrics,indent=2)+"\n"); return metrics


def main() -> None:
    parser=argparse.ArgumentParser(); parser.add_argument("--prepare",action="store_true"); parser.add_argument("--root",type=Path,required=True); parser.add_argument("--manifest",type=Path,required=True); parser.add_argument("--out",type=Path); parser.add_argument("--system",choices=("kuramoto64","nonlinear_heat_fem")); parser.add_argument("--seed",type=int); parser.add_argument("--device",default="cuda:1"); args=parser.parse_args(); root=args.root.resolve()
    if args.prepare: print(json.dumps(prepare(root,args.manifest.resolve()),indent=2))
    else: print(json.dumps(train(root,args.manifest.resolve(),args.out.resolve(),args.system,args.seed,args.device),indent=2))


if __name__ == "__main__": main()
