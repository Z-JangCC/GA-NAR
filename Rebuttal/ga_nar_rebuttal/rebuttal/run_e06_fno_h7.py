"""Heat-only FNO with the same H7 paired anchor and train/val/test split."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ganar.models.fno import FourierNeuralOperatorBaseline
from ganar.systems import make_system
from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.models.baselines import MatchedActivation
from ganar_lw_independent.training.trainer import seed_everything, train_model

from .run_e06_deeponet_h7 import sha


SYSTEM = "nonlinear_heat_fem"
ACTIVATION = "softplus"
SEEDS = (0, 1, 2)
STATUS = "EXPLORATORY_H7_HEAT_FNO_LEGACY_COMPARISON"


class PairedHeatFNO(nn.Module):
    def __init__(self, d: int, m: int, q_mean: np.ndarray, q_scale: np.ndarray,
                 width: int):
        super().__init__()
        self.anchor = MatchedActivation(d, m, activation=ACTIVATION, ff_width=256)
        for parameter in self.anchor.parameters():
            parameter.requires_grad_(False)
        self.anchor_only = True
        self.fno = FourierNeuralOperatorBaseline(d, m, width=width,
                                                  q_mean=q_mean, q_scale=q_scale)
        nn.init.zeros_(self.fno.proj2.weight)
        nn.init.zeros_(self.fno.proj2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.anchor(x) + self.fno(x)


def real_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() * (2 if parameter.is_complex() else 1)
               for parameter in model.parameters() if parameter.requires_grad)


def prepare(source: Path, workspace: Path, manifest_path: Path) -> dict:
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    data = load_independent_dataset(SYSTEM, source)
    dataset = source / "data_store/processed" / SYSTEM / "dataset.npz"
    fno_source = workspace.parents[1] / "ganar/models/fno.py"
    with np.load(dataset, allow_pickle=False) as raw:
        mean, scale = raw["q_mean"], raw["q_scale"]
    jobs = []
    for seed in SEEDS:
        warm = source / "ganar_lw_independent/results" / SYSTEM / "pm_softplus" / str(seed) / "checkpoint.pt"
        reference = (workspace / "rebuttal_runs/E06_H7_REPRESENTATIVE_V2/results" /
                     SYSTEM / "ganar_softplus" / str(seed) / "metrics.json")
        target = json.loads(reference.read_text())["parameter_count"]
        widths = [(abs(real_trainable_parameters(PairedHeatFNO(data.x.shape[1],
                    data.y.shape[1], mean, scale, width)) - target), width)
                  for width in range(8, 65)]
        gap, width = min(widths)
        count = real_trainable_parameters(PairedHeatFNO(data.x.shape[1],
                                       data.y.shape[1], mean, scale, width))
        jobs.append({"seed": seed, "width": width, "real_trainable_parameters": count,
                     "legacy_trainable_parameters": target, "relative_parameter_gap": gap / target,
                     "dataset_sha256": sha(dataset), "warm_checkpoint_sha256": sha(warm),
                     "reference_metrics_sha256": sha(reference)})
    manifest = {"status": "LOCKED_EXPLORATORY_HEAT_FNO_NOT_PAPER_FAITHFUL",
                "system": SYSTEM, "activation": ACTIVATION, "seeds": list(SEEDS),
                "source_root": str(source), "workspace": str(workspace),
                "code_sha256": sha(Path(__file__)), "fno_code_sha256": sha(fno_source),
                "epochs": 400, "patience": 50, "batch_size": 256,
                "optimizer": "AdamW", "lr_max": 1e-3, "lr_min": 1e-5,
                "order_namespace": "formal_common", "validation": "outer_val_MSE",
                "input_representation": "analytic Heat source field from q plus grid coordinates",
                "additional_physics_calls": 0, "test_used_for_selection": False,
                "jobs": jobs}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run(manifest_path: Path, out: Path, seed: int, device: str) -> dict:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("FNO E06 requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    manifest = json.loads(manifest_path.read_text())
    if manifest["code_sha256"] != sha(Path(__file__)):
        raise ValueError("Code changed after FNO manifest lock")
    workspace, source = Path(manifest["workspace"]), Path(manifest["source_root"])
    if manifest["fno_code_sha256"] != sha(workspace.parents[1] / "ganar/models/fno.py"):
        raise ValueError("FNO source changed after manifest lock")
    job, = (row for row in manifest["jobs"] if row["seed"] == seed)
    dataset = source / "data_store/processed" / SYSTEM / "dataset.npz"
    warm = source / "ganar_lw_independent/results" / SYSTEM / "pm_softplus" / str(seed) / "checkpoint.pt"
    reference = (workspace / "rebuttal_runs/E06_H7_REPRESENTATIVE_V2/results" /
                 SYSTEM / "ganar_softplus" / str(seed) / "metrics.json")
    for path, key in ((dataset, "dataset_sha256"), (warm, "warm_checkpoint_sha256"),
                      (reference, "reference_metrics_sha256")):
        if job[key] != sha(path):
            raise ValueError(f"Source changed: {path}")
    run_dir = out / SYSTEM / "fno" / str(seed)
    if run_dir.exists():
        raise FileExistsError(run_dir)
    data = load_independent_dataset(SYSTEM, source)
    with np.load(dataset, allow_pickle=False) as raw:
        q_mean, q_scale = raw["q_mean"], raw["q_scale"]
        z_mean, z_scale, q_test = raw["z_mean"], raw["z_scale"], raw["q"][data.test]
    seed_everything(seed)
    model = PairedHeatFNO(data.x.shape[1], data.y.shape[1], q_mean, q_scale, job["width"])
    model.anchor.load_state_dict(torch.load(warm, map_location="cpu", weights_only=False)["state_dict"], strict=True)
    if real_trainable_parameters(model) != job["real_trainable_parameters"]:
        raise ValueError("FNO parameter count changed")
    trained = train_model(model, data.x[data.train], data.y[data.train],
                          data.x[data.validation_outer], data.y[data.validation_outer],
                          seed=seed, epochs=manifest["epochs"], device=device,
                          order_namespace=manifest["order_namespace"], gradient_clip=1.0,
                          lr_max=manifest["lr_max"], lr_min=manifest["lr_min"])
    model.double().eval()
    with torch.no_grad():
        prediction = np.concatenate([
            model(torch.as_tensor(data.x[chunk], dtype=torch.float64, device=device)).cpu().numpy()
            for chunk in np.array_split(data.test, math.ceil(len(data.test) / 256))])
    physical = prediction * z_scale + z_mean
    physics = make_system(SYSTEM)
    residual = np.asarray([np.linalg.norm(physics.residual(y, q)) /
                           math.sqrt(physics.state_dimension)
                           for y, q in zip(physical, q_test)])
    if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
        raise ValueError("Nonfinite FNO prediction or residual")
    run_dir.mkdir(parents=True)
    checkpoint, vectors = run_dir / "checkpoint.pt", run_dir / "predictions_test.npz"
    torch.save({"state_dict": model.state_dict(), "seed": seed,
                "architecture": job, "status": STATUS}, checkpoint)
    np.savez_compressed(vectors, test_index=data.test, prediction_std=prediction,
                        physical_prediction=physical, residual_per_sample=residual)
    metrics = {"status": STATUS, "system": SYSTEM, "activation": ACTIVATION,
               "model": "paired_anchor_fno", "seed": seed,
               "protocol": "H7_PAIRED_ANCHOR_FNO_EXPLORATORY_V1",
               "mse_std": float(np.mean((prediction - data.y[data.test]) ** 2)),
               "residual_mean": float(np.mean(residual)),
               "residual_sample_sd": float(np.std(residual, ddof=1)),
               "real_trainable_parameters": job["real_trainable_parameters"],
               "legacy_trainable_parameters": job["legacy_trainable_parameters"],
               "relative_parameter_gap": job["relative_parameter_gap"],
               "epochs_completed": trained.epochs_completed, "best_epoch": trained.best_epoch,
               "best_val": trained.best_val, "training_wall_sec": trained.wall_time,
               "dataset_sha256": sha(dataset), "warm_checkpoint_sha256": sha(warm),
               "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors),
               "manifest_sha256": sha(manifest_path),
               "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
               "test_used_for_selection": False, "additional_physics_calls": 0,
               "paper_faithful_result": False,
               "claim_boundary": "Heat H7 legacy anchor-only comparison; analytic source transform and failed geometry gate must be disclosed."}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        manifest = prepare(args.source.resolve(), args.workspace.resolve(), args.manifest.resolve())
        print(json.dumps({"status": manifest["status"], "jobs": len(manifest["jobs"]),
                          "architecture": manifest["jobs"][0]["width"]}, indent=2))
    else:
        if args.out is None or args.seed is None:
            parser.error("--out and --seed are required to run")
        print(json.dumps(run(args.manifest.resolve(), args.out.resolve(),
                             args.seed, args.device), indent=2))


if __name__ == "__main__":
    main()
