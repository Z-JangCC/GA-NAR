"""Replay every original-budget active IEEE/Kuramoto center-bank checkpoint."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.baselines import MatchedReLU
from rebuttal.model import PaperFaithfulGANR


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_frozen_backbone(model: PaperFaithfulGANR, pm: MatchedReLU) -> None:
    source = pm.state_dict()
    target = model.backbone.state_dict()
    pairs = [("stem.weight", "stem.weight"), ("stem.bias", "stem.bias"),
             ("output.weight", "output.weight"), ("output.bias", "output.bias")]
    for layer in range(len(model.backbone.blocks)):
        pairs.extend([
            (f"norms.{layer}.scale", f"blocks.{layer}.norm.scale"),
            (f"blocks.{layer}.0.weight", f"blocks.{layer}.gate.weight"),
            (f"blocks.{layer}.0.bias", f"blocks.{layer}.gate.bias"),
            (f"blocks.{layer}.2.weight", f"blocks.{layer}.output.weight"),
            (f"blocks.{layer}.2.bias", f"blocks.{layer}.output.bias")])
    if any(not torch.equal(source[src], target[dst]) for src, dst in pairs):
        raise ValueError("Frozen backbone differs from seed-matched PM checkpoint")


def verify(workspace: Path, root: Path, config_path: Path, runs: Path,
           output: Path, table: Path) -> dict:
    torch.set_num_threads(1)
    workspace, root, config_path, runs, output, table = (path.resolve() for path in
                                                       (workspace, root, config_path, runs,
                                                        output, table))
    config = json.loads(config_path.read_text())
    summary_path = runs / "summary.json"
    summary = json.loads(summary_path.read_text())
    expected = {(system, bank, seed) for system in config["systems"]
                for bank in config["bank_seeds"] for seed in config["train_seeds"]}
    if (summary["status"] != "COMPLETE" or summary["jobs"] != len(expected) or
            summary["failures"] or summary["source_sha256"]["config"] != sha(config_path) or
            {(row["system"], row["bank_seed"], row["train_seed"])
             for row in summary["results"]} != expected or
            config["test_used_for_selection"] or config["geometry_gate_certified"]):
        raise ValueError("Cross-system active run matrix incomplete")
    release = workspace / config["source_release"]
    rows = []
    sources = {"config": sha(config_path), "launcher_summary": sha(summary_path),
               "code": sha(Path(__file__))}
    for system in config["systems"]:
        dataset_path = release / "data_store/processed" / system / "dataset.npz"
        with np.load(dataset_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
            q_mean, q_scale = data["q_mean"], data["q_scale"]
            z_mean, z_scale = data["z_mean"], data["z_scale"]
            train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        x_test = ((q[test] - q_mean) / q_scale).astype(np.float32)
        y_test = ((z[test] - z_mean) / z_scale).astype(np.float32)
        physics = make_system(system)
        sources[f"dataset/{system}"] = sha(dataset_path)
        for bank in config["bank_seeds"]:
            target_dir = root / config["target_roots"][system] / str(bank)
            target_path = target_dir / "targets.npz"
            target_manifest = json.loads((target_dir / "manifest.json").read_text())
            with np.load(target_path, allow_pickle=False) as target:
                indices = target["center_indices"].astype(int)
                centers, projector = target["centers"], target["projector"]
            if (target_manifest["source_sha256"]["targets"] != sha(target_path) or
                    len(indices) != config["geometry_centers"][system] or
                    not np.isin(indices, train).all() or
                    np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
                    not np.array_equal(centers, q[indices])):
                raise ValueError(f"Geometry target source differs: {system}/{bank}")
            sources[f"target/{system}/{bank}"] = sha(target_path)
            for seed in config["train_seeds"]:
                folder = runs / "runs" / system / str(bank) / str(seed)
                metrics_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                metrics = json.loads(metrics_path.read_text())
                pm_path = (release / "ganar_lw_independent/results" / system /
                           "pm_relu" / str(seed) / "checkpoint.pt")
                if (metrics["status"] != config["protocol_id"] or
                        metrics["system"] != system or metrics["bank_seed"] != bank or
                        metrics["train_seed"] != seed or metrics["source_sha256"]["config"] != sha(config_path) or
                        metrics["source_sha256"]["dataset"] != sha(dataset_path) or
                        metrics["source_sha256"]["target"] != sha(target_path) or
                        metrics["source_sha256"]["pm_checkpoint"] != sha(pm_path) or
                        metrics["source_sha256"]["checkpoint"] != sha(checkpoint_path) or
                        metrics["test_used_for_selection"] or metrics["paper_faithful_result"] or
                        metrics["geometry_gate_certified"]):
                    raise ValueError(f"Active run provenance differs: {system}/{bank}/{seed}")
                state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
                model = PaperFaithfulGANR(q.shape[1], z.shape[1], projector, "relu",
                                          hidden_dim=config["hidden_dim"],
                                          ff_width=config["ff_width"], layers=config["layers"],
                                          adapter_scale=config["adapter_scale"],
                                          highway_seed=20261109 + seed,
                                          learnable_layer_scale=config["learnable_layer_scale"])
                model.load_state_dict(state, strict=True)
                pm = MatchedReLU(q.shape[1], z.shape[1], ff_width=config["ff_width"])
                pm.load_state_dict(torch.load(pm_path, map_location="cpu", weights_only=False)["state_dict"],
                                   strict=True)
                check_frozen_backbone(model, pm)
                model.double().eval()
                pm.double().eval()
                with torch.no_grad():
                    prediction = np.concatenate([
                        model(torch.as_tensor(x_test[start:start + 256], dtype=torch.float64)).numpy()
                        for start in range(0, len(test), 256)])
                    pm_prediction = np.concatenate([
                        pm(torch.as_tensor(x_test[start:start + 256], dtype=torch.float64)).numpy()
                        for start in range(0, len(test), 256)])
                    scale = model.layer_scale.detach().clone()
                    model.layer_scale.zero_()
                    zero_modulation = np.concatenate([
                        model(torch.as_tensor(x_test[start:start + 256], dtype=torch.float64)).numpy()
                        for start in range(0, len(test), 256)])
                    model.layer_scale.copy_(scale)
                zero_modulation_error = float(np.max(np.abs(zero_modulation - pm_prediction)))
                prediction_change_rms = float(np.sqrt(np.mean((prediction - zero_modulation) ** 2)))
                if (zero_modulation_error > 1e-10 or prediction_change_rms <= 1e-10 or
                        float(torch.linalg.vector_norm(state["layer_scale"])) <= 1e-10):
                    raise ValueError(f"Active modulation path is not verified: {system}/{bank}/{seed}")
                mse = float(np.mean((prediction - y_test) ** 2))
                pm_mse = float(np.mean((pm_prediction - y_test) ** 2))
                residual = statistics.mean(
                    float(np.linalg.norm(physics.residual(state, forcing)) /
                          math.sqrt(physics.state_dimension))
                    for state, forcing in zip(prediction * z_scale + z_mean, q[test]))
                pm_residual = statistics.mean(
                    float(np.linalg.norm(physics.residual(state, forcing)) /
                          math.sqrt(physics.state_dimension))
                    for state, forcing in zip(pm_prediction * z_scale + z_mean, q[test]))
                rows.append({"system": system, "bank_seed": bank, "train_seed": seed,
                             "mse_std": mse, "pm_mse_std": pm_mse,
                             "mse_gain_pct": 100 * (1 - mse / pm_mse),
                             "physical_residual_mean": residual,
                             "pm_physical_residual_mean": pm_residual,
                             "residual_gain_pct": 100 * (1 - residual / pm_residual),
                             "best_epoch": metrics["best_epoch"],
                             "layer_scale_norm": float(torch.linalg.vector_norm(state["layer_scale"])),
                             "zero_modulation_pm_max_abs": zero_modulation_error,
                             "prediction_change_rms": prediction_change_rms,
                             "checkpoint_sha256": sha(checkpoint_path),
                             "metrics_sha256": sha(metrics_path)})
    by_system = []
    for system in config["systems"]:
        subset = [row for row in rows if row["system"] == system]
        bank_means = [statistics.mean(row["mse_std"] for row in subset if row["bank_seed"] == bank)
                      for bank in config["bank_seeds"]]
        by_system.append({"system": system, "runs": len(subset),
                          "mse_mean": statistics.mean(row["mse_std"] for row in subset),
                          "pm_mse_mean": statistics.mean(row["pm_mse_std"] for row in subset),
                          "residual_mean": statistics.mean(row["physical_residual_mean"] for row in subset),
                          "pm_residual_mean": statistics.mean(row["pm_physical_residual_mean"] for row in subset),
                          "mse_wins": sum(row["mse_std"] < row["pm_mse_std"] for row in subset),
                          "residual_wins": sum(row["physical_residual_mean"] < row["pm_physical_residual_mean"] for row in subset),
                          "bank_mean_mse_range_pct": 100 * (max(bank_means) - min(bank_means)) /
                                                     statistics.mean(bank_means),
                          "bank_mean_mse_wins": sum(mean < statistics.mean(
                              row["pm_mse_std"] for row in subset if row["bank_seed"] == bank)
                                                    for bank, mean in zip(config["bank_seeds"], bank_means))})
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    sources["table"] = sha(table)
    report = {"status": "PASS_18_ORIGINAL_BUDGET_ACTIVE_CHECKPOINT_REPLAYS_EXPLORATORY",
              "rows": rows, "by_system": by_system,
              "test_used_for_selection": False, "paper_faithful_result": False,
              "original_appendix_j_certified": False,
              "source_sha256": sources,
              "claim_boundary": "Original-budget active IEEE/Kuramoto runs are fully reported by bank and seed; original Appendix J is not certified and favorable outcomes are not assumed."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace, args.root, args.config, args.runs, args.out, args.table)
    print(json.dumps({"status": result["status"], "by_system": result["by_system"]}, indent=2))


if __name__ == "__main__":
    main()
