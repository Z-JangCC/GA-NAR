"""Train a capacity-matched H7 control with the original paired PM anchor."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.models.ablation import GenericAblation
from ganar_lw_independent.training.trainer import seed_everything, train_model


STATUS = "E06_CAPACITY_MATCHED_CONTROL_EXPLORATORY_NOT_PAPER_FAITHFUL"
SETTINGS = {"ieee118_acpf": "relu", "kuramoto64": "relu",
            "nonlinear_heat_fem": "softplus"}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matched_width(input_dim: int, output_dim: int, target: int, mode: str) -> int:
    feature_dim = input_dim if mode == "capacity" else 3 * input_dim + 3
    per_width = feature_dim + output_dim + 1
    return max(1, round((target - output_dim) / per_width))


def train(source: Path, output: Path, system: str, mode: str,
          seed: int, epochs: int, device: str) -> dict:
    source, output = source.resolve(), output.resolve()
    if system not in SETTINGS or mode not in ("capacity", "generic") or seed not in (0, 1, 2):
        raise ValueError("unregistered E06 setting, mode or seed")
    activation = SETTINGS[system]
    method = f"{mode}_matched_{activation}"
    run_dir = output / system / method / str(seed)
    if (run_dir / "metrics.json").exists():
        raise FileExistsError(f"E06 capacity-matched run already exists: {run_dir}")
    dataset_path = source / "data_store/processed" / system / "dataset.npz"
    geometry_path = source / "data_store/geometry" / system / "geometry.npz"
    warm_path = source / "ganar_lw_independent/results" / system / f"pm_{activation}" / str(seed) / "checkpoint.pt"
    reference_path = source.parents[0] / "Rebuttal/ga_nar_rebuttal/rebuttal_runs/E06_H7_REPRESENTATIVE_V2/results" / system / f"ganar_{activation}" / str(seed) / "metrics.json"
    if not warm_path.is_file() or not reference_path.is_file():
        raise FileNotFoundError("paired PM checkpoint or reference adapter is missing")
    reference = json.loads(reference_path.read_text())
    target = int(reference["parameter_count"])
    data = load_independent_dataset(system, source)
    d, m = data.x.shape[1], data.y.shape[1]
    width = matched_width(d, m, target, mode)
    seed_everything(seed)
    model = GenericAblation(d, m, data.projector, activation, mode,
                            geometry_x=data.geometry_x,
                            rho_target=data.rho, pi_target=data.pi,
                            correction_width=width)
    warm = torch.load(warm_path, map_location="cpu", weights_only=False)["state_dict"]
    model.anchor.load_state_dict(warm, strict=True)
    model.anchor_only = True
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.correction.parameters():
        parameter.requires_grad_(True)
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    relative_gap = abs(trainable - target) / target
    if relative_gap > 0.001:
        raise ValueError(f"E06 trainable parameter mismatch: {relative_gap}")
    result = train_model(
        model, data.x[data.train], data.y[data.train],
        data.x[data.validation_outer], data.y[data.validation_outer],
        seed=seed, epochs=epochs, device=device, order_namespace="formal_common",
        gradient_clip=1.0, lr_max=1e-3)
    active = sum(parameter.numel() for parameter in model.correction.parameters()
                 if parameter.grad is not None and parameter.grad.abs().sum() > 0)
    model = model.double().eval()
    with torch.no_grad():
        prediction = model(torch.as_tensor(data.x[data.test], dtype=torch.float64,
                                                 device=result.device)).cpu().numpy()
    mse = float(np.mean((prediction - data.y[data.test]) ** 2))
    with np.load(dataset_path, allow_pickle=False) as raw:
        z_mean, z_scale = raw["z_mean"], raw["z_scale"]
        physical_q = raw["q"][data.test]
    physical = prediction * z_scale + z_mean
    system_impl = make_system(system)
    residual = np.array([np.linalg.norm(system_impl.residual(state, qq)) /
                         math.sqrt(system_impl.state_dimension)
                         for state, qq in zip(physical, physical_q)])
    if not np.isfinite(residual).all():
        raise ValueError("nonfinite E06 physical residual")
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path, vectors_path = run_dir / "checkpoint.pt", run_dir / "predictions_test.npz"
    torch.save({"state_dict": model.state_dict(), "system": system,
                "method": method, "mode": mode, "seed": seed, "status": STATUS}, checkpoint_path)
    np.savez_compressed(vectors_path, test_index=data.test, prediction_std=prediction,
                        physical_prediction=physical, residual_per_sample=residual)
    report = {"status": STATUS, "system": system, "activation": activation,
              "method": method, "mode": mode, "seed": seed,
              "protocol": "H7_PAIRED_ANCHOR_CAPACITY_MATCHED_EXPLORATORY_V1",
              "epochs_requested": epochs, "epochs_completed": result.epochs_completed,
              "best_epoch": result.best_epoch, "best_val": result.best_val,
              "training_wall_sec": result.wall_time,
              "mse_std": mse, "residual_mean": float(np.mean(residual)),
              "residual_sample_sd": float(np.std(residual, ddof=1)),
              "trainable_parameters": trainable,
              "active_parameters_last_step": active,
              "reference_trainable_parameters": target,
              "relative_parameter_gap": relative_gap,
              "correction_width": width,
              "physical_geometry_features": mode == "generic",
              "warm_anchor_exact": all(torch.equal(
                  model.state_dict()["anchor." + key].cpu(),
                  value.to(model.state_dict()["anchor." + key].dtype))
                  for key, value in warm.items()),
              "test_used_for_selection": False, "paper_faithful_result": False,
              "dataset_sha256": sha(dataset_path), "geometry_sha256": sha(geometry_path),
              "warm_checkpoint_sha256": sha(warm_path),
              "reference_metrics_sha256": sha(reference_path),
              "checkpoint_sha256": sha(checkpoint_path),
              "vectors_sha256": sha(vectors_path),
              "code_sha256": sha(Path(__file__)),
              "scope": "Capacity-matched legacy H7 control with fixed split, seed, PM warm anchor and optimization budget. Generic mode uses train-bank physical geometry features; Capacity mode uses only the raw input. Neither verifies the submitted layer-wise mechanism."}
    if not report["warm_anchor_exact"]:
        raise ValueError("paired PM anchor changed during E06 control training")
    (run_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", choices=list(SETTINGS), required=True)
    parser.add_argument("--mode", choices=("capacity", "generic"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    report = train(args.source, args.out, args.system, args.mode,
                   args.seed, args.epochs, args.device)
    print(json.dumps({key: report[key] for key in
                      ("status", "system", "method", "seed", "mse_std", "residual_mean",
                       "trainable_parameters", "relative_parameter_gap")}, indent=2))


if __name__ == "__main__":
    main()
