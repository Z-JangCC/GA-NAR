"""Locked, paired-anchor DeepONet comparator for the three H7 systems."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ganar.systems import make_system
from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.models.baselines import MatchedActivation, MatchedReLU
from ganar_lw_independent.training.trainer import seed_everything, train_model


SETTINGS = {"ieee118_acpf": "relu", "kuramoto64": "relu",
            "nonlinear_heat_fem": "softplus"}
SEEDS = (0, 1, 2)
STATUS = "EXPLORATORY_H7_DEEPONET_LEGACY_COMPARISON"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class PairedDeepONet(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, activation: str,
                 width: int, rank: int):
        super().__init__()
        self.anchor = (MatchedReLU(input_dim, output_dim, ff_width=256)
                       if activation == "relu" else
                       MatchedActivation(input_dim, output_dim,
                                         activation=activation, ff_width=256))
        for parameter in self.anchor.parameters():
            parameter.requires_grad_(False)
        self.anchor_only = True  # Enables the same epoch-0 anchor selection.
        self.branch = nn.Sequential(nn.Linear(input_dim, width), nn.GELU(),
                                    nn.Linear(width, width), nn.GELU(),
                                    nn.Linear(width, rank))
        self.trunk = nn.Sequential(nn.Linear(2, width), nn.GELU(),
                                   nn.Linear(width, width), nn.GELU(),
                                   nn.Linear(width, rank))
        self.input_skip = nn.Linear(input_dim, output_dim)
        if activation == "softplus" and output_dim == 529:
            axis = torch.linspace(-1, 1, 23)
            xx, yy = torch.meshgrid(axis, axis, indexing="ij")
            coordinates = torch.stack((xx.flatten(), yy.flatten()), dim=-1)
        else:
            coordinates = torch.stack((torch.linspace(-1, 1, output_dim),
                                       torch.zeros(output_dim)), dim=-1)
        self.register_buffer("coordinates", coordinates)
        nn.init.zeros_(self.branch[-1].weight)
        nn.init.zeros_(self.branch[-1].bias)
        nn.init.zeros_(self.input_skip.weight)
        nn.init.zeros_(self.input_skip.bias)
        self.rank = rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        branch = self.branch(x)
        trunk = self.trunk(self.coordinates.to(x))
        correction = (branch @ trunk.T) / math.sqrt(self.rank)
        return self.anchor(x) + correction + self.input_skip(x)


def trainable_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def select_architecture(d: int, m: int, activation: str, target: int) -> dict:
    candidates = []
    for rank in (32, 64, 96, 128):
        for width in range(96, 513):
            count = (2 * width * width + (d + 6 + 2 * rank) * width +
                     2 * rank + d * m + m)
            candidates.append((abs(count - target), rank, width, count))
    gap, rank, width, count = min(candidates)
    if trainable_count(PairedDeepONet(d, m, activation, width, rank)) != count:
        raise ValueError("DeepONet analytic parameter count is incorrect")
    if gap / target > 0.005:
        raise ValueError(f"No DeepONet within 0.5% of {target} trainable parameters")
    return {"width": width, "rank": rank, "trainable_parameters": count,
            "reference_trainable_parameters": target,
            "relative_parameter_gap": gap / target}


def prepare(source: Path, workspace: Path, manifest_path: Path) -> dict:
    if manifest_path.exists():
        raise FileExistsError(manifest_path)
    jobs = []
    for system, activation in SETTINGS.items():
        data = load_independent_dataset(system, source)
        dataset = source / "data_store/processed" / system / "dataset.npz"
        for seed in SEEDS:
            warm = source / "ganar_lw_independent/results" / system / f"pm_{activation}" / str(seed) / "checkpoint.pt"
            reference = workspace / "rebuttal_runs/E06_H7_REPRESENTATIVE_V2/results" / system / f"ganar_{activation}" / str(seed) / "metrics.json"
            if not warm.is_file() or not reference.is_file():
                raise FileNotFoundError(f"Missing H7 seed-matched input: {system}/{seed}")
            ref = json.loads(reference.read_text())
            arch = select_architecture(data.x.shape[1], data.y.shape[1], activation,
                                       int(ref["parameter_count"]))
            jobs.append({"system": system, "activation": activation, "seed": seed,
                         "dataset_sha256": sha(dataset), "warm_checkpoint_sha256": sha(warm),
                         "reference_metrics_sha256": sha(reference), **arch})
    manifest = {"status": "LOCKED_EXPLORATORY_LEGACY_H7_NOT_PAPER_FAITHFUL",
                "source_root": str(source), "workspace": str(workspace),
                "code_sha256": sha(Path(__file__)), "seeds": list(SEEDS),
                "epochs": 400, "patience": 50, "batch_size": 256,
                "optimizer": "AdamW", "lr_max": 1e-3, "lr_min": 1e-5,
                "order_namespace": "formal_common", "validation": "outer_val_MSE",
                "test_used_for_selection": False, "extra_physics_calls": 0,
                "input_representation": "same standardized q as H7, fixed output coordinates",
                "jobs": jobs}
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def run(manifest_path: Path, out: Path, system: str, seed: int, device: str) -> dict:
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("E06 DeepONet requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    manifest = json.loads(manifest_path.read_text())
    if manifest["code_sha256"] != sha(Path(__file__)):
        raise ValueError("Code changed after manifest lock")
    job, = (item for item in manifest["jobs"]
            if item["system"] == system and item["seed"] == seed)
    source = Path(manifest["source_root"])
    workspace = Path(manifest["workspace"])
    activation = job["activation"]
    dataset = source / "data_store/processed" / system / "dataset.npz"
    warm = source / "ganar_lw_independent/results" / system / f"pm_{activation}" / str(seed) / "checkpoint.pt"
    reference = workspace / "rebuttal_runs/E06_H7_REPRESENTATIVE_V2/results" / system / f"ganar_{activation}" / str(seed) / "metrics.json"
    for path, key in ((dataset, "dataset_sha256"), (warm, "warm_checkpoint_sha256"),
                      (reference, "reference_metrics_sha256")):
        if sha(path) != job[key]:
            raise ValueError(f"Source changed after manifest lock: {path}")
    run_dir = out / system / "deeponet" / str(seed)
    if run_dir.exists():
        raise FileExistsError(run_dir)
    data = load_independent_dataset(system, source)
    seed_everything(seed)
    model = PairedDeepONet(data.x.shape[1], data.y.shape[1], activation,
                           job["width"], job["rank"])
    state = torch.load(warm, map_location="cpu", weights_only=False)["state_dict"]
    model.anchor.load_state_dict(state, strict=True)
    if trainable_count(model) != job["trainable_parameters"]:
        raise ValueError("Trainable parameter count differs from locked manifest")
    result = train_model(model, data.x[data.train], data.y[data.train],
                         data.x[data.validation_outer], data.y[data.validation_outer],
                         seed=seed, epochs=manifest["epochs"], device=device,
                         order_namespace=manifest["order_namespace"], gradient_clip=1.0,
                         lr_max=manifest["lr_max"], lr_min=manifest["lr_min"])
    model.double().eval()
    predictions = []
    with torch.no_grad():
        for chunk in np.array_split(data.test, max(1, math.ceil(len(data.test) / 256))):
            predictions.append(model(torch.as_tensor(data.x[chunk], dtype=torch.float64,
                                                       device=device)).cpu().numpy())
    prediction = np.concatenate(predictions)
    mse = float(np.mean((prediction - data.y[data.test]) ** 2))
    with np.load(dataset, allow_pickle=False) as raw:
        z_mean, z_scale, q_test = raw["z_mean"], raw["z_scale"], raw["q"][data.test]
    physical = prediction * z_scale + z_mean
    physics = make_system(system)
    residual = np.asarray([np.linalg.norm(physics.residual(y, q)) /
                           math.sqrt(physics.state_dimension)
                           for y, q in zip(physical, q_test)])
    if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
        raise ValueError("Nonfinite test prediction or physical residual")
    run_dir.mkdir(parents=True)
    checkpoint = run_dir / "checkpoint.pt"
    vectors = run_dir / "predictions_test.npz"
    torch.save({"state_dict": model.state_dict(), "system": system,
                "seed": seed, "architecture": job, "status": STATUS}, checkpoint)
    np.savez_compressed(vectors, test_index=data.test, prediction_std=prediction,
                        physical_prediction=physical, residual_per_sample=residual)
    report = {"status": STATUS, "system": system, "activation": activation,
              "model": "paired_anchor_deeponet", "seed": seed,
              "protocol": "H7_PAIRED_ANCHOR_OPERATOR_EXPLORATORY_V1",
              "mse_std": mse, "residual_mean": float(np.mean(residual)),
              "residual_sample_sd": float(np.std(residual, ddof=1)),
              "trainable_parameters": job["trainable_parameters"],
              "reference_trainable_parameters": job["reference_trainable_parameters"],
              "relative_parameter_gap": job["relative_parameter_gap"],
              "epochs_completed": result.epochs_completed, "best_epoch": result.best_epoch,
              "best_val": result.best_val, "training_wall_sec": result.wall_time,
              "manifest_sha256": sha(manifest_path), "dataset_sha256": sha(dataset),
              "warm_checkpoint_sha256": sha(warm),
              "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors),
              "test_used_for_selection": False, "paper_faithful_result": False,
              "additional_physics_calls": 0,
              "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
              "claim_boundary": "H7 legacy anchor-only comparison; failed geometry gate prevents a final GA-NAR superiority claim."}
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--system", choices=SETTINGS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    if args.prepare:
        result = prepare(args.source.resolve(), args.workspace.resolve(), args.manifest.resolve())
        print(json.dumps({"status": result["status"], "jobs": len(result["jobs"])}, indent=2))
    else:
        if args.out is None or args.system is None or args.seed is None:
            parser.error("--out, --system and --seed are required to run")
        result = run(args.manifest.resolve(), args.out.resolve(), args.system,
                     args.seed, args.device)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
