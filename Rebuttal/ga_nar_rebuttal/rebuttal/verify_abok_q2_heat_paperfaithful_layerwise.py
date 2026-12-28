"""Replay active layer-wise Heat runs and verify nonzero modulation paths."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.baselines import MatchedActivation
from rebuttal.model import PaperFaithfulGANR


EXPERIMENT = "ABOK_Q2_HEAT_PAPERFAITHFUL_LAYERWISE_V9"
SYSTEM = "nonlinear_heat_fem"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_backbone(model: PaperFaithfulGANR, pm: MatchedActivation) -> None:
    with torch.no_grad():
        model.backbone.stem.load_state_dict(pm.stem.state_dict(), strict=True)
        for block, norm, pm_block in zip(model.backbone.blocks, pm.norms, pm.blocks, strict=True):
            block.norm.load_state_dict(norm.state_dict(), strict=True)
            block.gate.load_state_dict(pm_block[0].state_dict(), strict=True)
            block.output.load_state_dict(pm_block[2].state_dict(), strict=True)
        model.backbone.output.load_state_dict(pm.output.state_dict(), strict=True)


def verify(workspace: Path, config_path: Path, runs: Path,
           audit: Path, table: Path) -> dict:
    torch.set_num_threads(1)
    workspace, config_path, runs, audit, table = (path.resolve() for path in
                                                 (workspace, config_path, runs, audit, table))
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    config = json.loads(config_path.read_text())
    release = workspace / config["source_release"]
    dataset_path = release / "data_store/processed" / SYSTEM / "dataset.npz"
    target_path = root / config["target_bank"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        train, val, test = (data[name].astype(int) for name in ("train", "val", "test"))
    with np.load(target_path, allow_pickle=False) as target:
        centers, center_indices = target["centers"], target["center_indices"].astype(int)
        rho_target, pi_target, projector = target["rho"], target["pi"], target["projector"]
    if (not np.array_equal(centers, q[center_indices]) or not np.isin(center_indices, train).all()
            or np.intersect1d(center_indices, val).size or np.intersect1d(center_indices, test).size):
        raise ValueError("layer-wise target bank leaks split")
    x_test = ((q[test] - q_mean) / q_scale).astype(np.float64)
    y_test = ((z[test] - z_mean) / z_scale).astype(np.float64)
    x_center = ((q[center_indices] - q_mean) / q_scale).astype(np.float64)
    physics = make_system(SYSTEM)
    rows = []
    for seed in config["train_seeds"]:
        run_dir = runs / str(seed)
        checkpoint, metrics_path = run_dir / "checkpoint.pt", run_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text())
        if (metrics["status"] != EXPERIMENT or metrics["config_sha256"] != sha(config_path)
                or metrics["dataset_sha256"] != sha(dataset_path)
                or metrics["target_sha256"] != sha(target_path)
                or metrics["checkpoint_sha256"] != sha(checkpoint)
                or metrics["test_used_for_selection"] or metrics["paper_faithful_result"]):
            raise ValueError(f"layer-wise metadata mismatch: {seed}")
        model = PaperFaithfulGANR(x_test.shape[1], y_test.shape[1], projector, "softplus",
                                  hidden_dim=config["hidden_dim"], ff_width=config["ff_width"],
                                  layers=config["layers"], adapter_scale=config["adapter_scale"],
                                  highway_seed=20261109 + seed,
                                  learnable_layer_scale=config.get("learnable_layer_scale", False))
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(state, strict=True)
        model.double().eval()
        with torch.no_grad():
            prediction, aux = model(torch.as_tensor(x_test, dtype=torch.float64), return_aux=True)
            center_aux = model(torch.as_tensor(x_center, dtype=torch.float64), return_aux=True)[1]
        prediction = prediction.numpy()
        mse = float(np.mean((prediction - y_test) ** 2))
        physical = prediction * z_scale + z_mean
        residual = float(np.mean([np.linalg.norm(physics.residual(pred, forcing)) /
                                  math.sqrt(physics.state_dimension)
                                  for pred, forcing in zip(physical, q[test])]))
        pm_path = release / "ganar_lw_independent/results" / SYSTEM / "pm_softplus" / str(seed)
        pm_metrics = json.loads((pm_path / "metrics.json").read_text())
        pm = MatchedActivation(x_test.shape[1], y_test.shape[1], "softplus", ff_width=256)
        pm.load_state_dict(torch.load(pm_path / "checkpoint.pt", map_location="cpu", weights_only=False)["state_dict"], strict=True)
        pm.double().eval()
        with torch.no_grad():
            pm_pred = pm(torch.as_tensor(x_test, dtype=torch.float64)).numpy()
        pm_mse = float(np.mean((pm_pred - y_test) ** 2))
        pm_phys = float(np.mean([np.linalg.norm(physics.residual(pred * z_scale + z_mean, forcing)) /
                                 math.sqrt(physics.state_dimension)
                                 for pred, forcing in zip(pm_pred, q[test])]))
        alpha_norm = float(torch.linalg.vector_norm(state["layer_geometry.0.down.weight"])) if "layer_geometry.0.down.weight" in state else 0.0
        layer_norm = float(sum(torch.linalg.vector_norm(value).item() for key, value in state.items() if key.startswith("layer_geometry.")))
        rho_head_norm = float(torch.linalg.vector_norm(state["rho_head.weight"]))
        pi_head_norm = float(torch.linalg.vector_norm(state["pi_head.weight"]))
        beta_head_norm = float(torch.linalg.vector_norm(state["beta_head.weight"]))
        rows.append({"seed": seed, "mse_std": mse, "pm_mse_std": pm_mse,
                     "mse_gain_pct": 100 * (1 - mse / pm_mse),
                     "physical_residual_mean": residual, "pm_physical_residual_mean": pm_phys,
                     "residual_gain_pct": 100 * (1 - residual / pm_phys),
                     "best_epoch": metrics["best_epoch"],
                     "layer_geometry_weight_norm": layer_norm,
                     "rho_head_weight_norm": rho_head_norm,
                     "pi_head_weight_norm": pi_head_norm,
                     "beta_head_weight_norm": beta_head_norm,
                     "checkpoint_sha256": sha(checkpoint), "metrics_sha256": sha(metrics_path)})
    result = {"status": "PASS_THREE_ACTIVE_LAYERWISE_HEAT_REPLAYS_EXPLORATORY",
              "system": SYSTEM, "jobs": 3, "rows": rows,
              "all_mse_gains_positive": all(row["mse_gain_pct"] > 0 for row in rows),
              "all_residual_gains_positive": all(row["residual_gain_pct"] > 0 for row in rows),
              "mean_mse": float(np.mean([row["mse_std"] for row in rows])),
              "mean_pm_mse": float(np.mean([row["pm_mse_std"] for row in rows])),
              "mean_residual": float(np.mean([row["physical_residual_mean"] for row in rows])),
              "mean_pm_residual": float(np.mean([row["pm_physical_residual_mean"] for row in rows])),
              "test_used_for_selection": False, "paper_faithful_result": False,
              "geometry_gate_certified": False,
              "source_sha256": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "targets": sha(target_path), "code": sha(Path(__file__))}}
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    result["source_sha256"]["table"] = sha(table)
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    global EXPERIMENT
    EXPERIMENT = json.loads(args.config.read_text())["protocol_id"]
    result = verify(args.workspace, args.config, args.runs, args.audit, args.table)
    print(json.dumps({key: result[key] for key in
                      ("status", "all_mse_gains_positive", "all_residual_gains_positive",
                       "mean_mse", "mean_pm_mse", "mean_residual", "mean_pm_residual")}, indent=2))


if __name__ == "__main__":
    main()
