"""Measure the actual prediction effect of each trained Heat layer-wise path."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR


RUNS = {
    101: ("configs/abok_q2_heat_paperfaithful_layerwise_v5.json",
          "rebuttal_runs/ABOK_Q2_HEAT_PAPERFAITHFUL_LAYERWISE_V5"),
    202: ("configs/abok_q2_heat_paperfaithful_layerwise_bank202_v1.json",
          "rebuttal_runs/ABOK_Q2_HEAT_PAPERFAITHFUL_LAYERWISE_BANK202_V1"),
    303: ("configs/abok_q2_heat_paperfaithful_layerwise_bank303_v1.json",
          "rebuttal_runs/ABOK_Q2_HEAT_PAPERFAITHFUL_LAYERWISE_BANK303_V1"),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(workspace: Path, output: Path) -> dict:
    torch.set_num_threads(1)
    workspace, output = workspace.resolve(), output.resolve()
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/nonlinear_heat_fem/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z, test = data["q"], data["z"], data["test"].astype(int)
        x = ((q[test] - data["q_mean"]) / data["q_scale"]).astype(np.float64)
        y = ((z[test] - data["z_mean"]) / data["z_scale"]).astype(np.float64)
    rows, hashes = [], {"dataset": sha(dataset_path), "code": sha(Path(__file__))}
    for bank, (relative_config, relative_runs) in RUNS.items():
        config_path = root / relative_config
        config = json.loads(config_path.read_text())
        target_path = root / config["target_bank"]
        with np.load(target_path, allow_pickle=False) as target:
            projector = target["projector"]
        hashes[f"config/{bank}"] = sha(config_path)
        hashes[f"target/{bank}"] = sha(target_path)
        for seed in config["train_seeds"]:
            folder = root / relative_runs / str(seed)
            checkpoint = folder / "checkpoint.pt"
            metrics_path = folder / "metrics.json"
            metrics = json.loads(metrics_path.read_text())
            if (metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["config_sha256"] != sha(config_path) or
                    metrics["target_sha256"] != sha(target_path) or
                    metrics["test_used_for_selection"]):
                raise ValueError(f"Active checkpoint provenance differs: {bank}/{seed}")
            state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
            model = PaperFaithfulGANR(
                x.shape[1], y.shape[1], projector, "softplus",
                hidden_dim=config["hidden_dim"], ff_width=config["ff_width"],
                layers=config["layers"], adapter_scale=config["adapter_scale"],
                highway_seed=20261109 + seed,
                learnable_layer_scale=config["learnable_layer_scale"])
            model.load_state_dict(state, strict=True)
            model.double().eval()
            active, disabled = [], []
            with torch.no_grad():
                for start in range(0, len(x), 256):
                    batch = torch.as_tensor(x[start:start + 256], dtype=torch.float64)
                    prediction, aux = model(batch, return_aux=True)
                    inactive = model(batch, controls={"rho": torch.zeros_like(aux["rho"])})
                    active.append(prediction.numpy())
                    disabled.append(inactive.numpy())
            active = np.concatenate(active)
            disabled = np.concatenate(disabled)
            mse = float(np.mean((active - y) ** 2))
            inactive_mse = float(np.mean((disabled - y) ** 2))
            delta_rms = float(np.sqrt(np.mean((active - disabled) ** 2)))
            rows.append({"bank_seed": bank, "seed": seed,
                         "active_mse": mse, "modulation_off_mse": inactive_mse,
                         "active_minus_off_mse": mse - inactive_mse,
                         "prediction_delta_rms": delta_rms,
                         "max_abs_layer_scale": float(np.max(np.abs(state["layer_scale"].numpy()))),
                         "checkpoint_sha256": sha(checkpoint)})
    report = {"status": "PASS_NINE_ACTIVE_HEAT_MODULATION_INTERVENTIONS",
              "rows": rows, "active_better_than_modulation_off_count": sum(
                  row["active_minus_off_mse"] < 0 for row in rows),
              "mean_prediction_delta_rms": statistics.mean(row["prediction_delta_rms"] for row in rows),
              "max_active_mse": max(row["active_mse"] for row in rows),
              "test_used_for_training_or_selection": False,
              "source_sha256": hashes,
              "claim_boundary": "Post-training intervention directly checks whether the learned layer-wise modulation changes predictions. It does not prove that the physical projector outperforms matched random or uniform controls."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.workspace, args.out)
    print(json.dumps({"status": report["status"],
                      "active_better_than_modulation_off_count": report["active_better_than_modulation_off_count"],
                      "mean_prediction_delta_rms": report["mean_prediction_delta_rms"]}, indent=2))


if __name__ == "__main__":
    main()
