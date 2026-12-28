"""Recover Heat checkpoint selection terms from immutable validation data."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.physics_torch import HeatFEMTorchResidual
from ganar_lw_independent.run_one import build_model


ROOTS = {
    "table3": "GA_NAR_LW_LATEST_REPRO_RELEASE",
    "table9": "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(workspace: Path, output: Path) -> dict:
    workspace, output = workspace.resolve(), output.resolve()
    rows = []
    sources = {}
    for protocol, dirname in ROOTS.items():
        root = workspace / dirname
        data = load_independent_dataset("nonlinear_heat_fem", root)
        dataset_path = root / "data_store/processed/nonlinear_heat_fem/dataset.npz"
        with np.load(dataset_path, allow_pickle=False) as saved:
            q_val = torch.as_tensor(saved["q"][data.validation_outer], dtype=torch.float32)
            residual_fn = HeatFEMTorchResidual(saved["z_mean"], saved["z_scale"])
        x_val = torch.as_tensor(data.x[data.validation_outer], dtype=torch.float32)
        y_val = torch.as_tensor(data.y[data.validation_outer], dtype=torch.float32)
        sources[protocol] = {"dataset_sha256": sha(dataset_path),
                             "trainer_sha256": sha(root / "ganar_lw_independent/training/trainer.py"),
                             "model_sha256": sha(root / "ganar_lw_independent/models/layerwise_ganar.py")}
        for activation in ("relu", "softplus"):
            for seed in (0, 1, 2):
                run_dir = root / "ganar_lw_independent/results/nonlinear_heat_fem" / f"ganar_{activation}" / str(seed)
                metrics_path, checkpoint_path = run_dir / "metrics.json", run_dir / "checkpoint.pt"
                metrics = json.loads(metrics_path.read_text())
                model = build_model(f"ganar_{activation}", data, anchor_features=False)
                model.anchor_only = True
                state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
                model.load_state_dict(state, strict=True)
                model.float().eval()
                prediction_terms, residual_terms = [], []
                with torch.no_grad():
                    for start in range(0, len(x_val), 256):
                        stop = start + 256
                        prediction = model(x_val[start:stop])
                        prediction_terms.append(float((prediction - y_val[start:stop]).square().mean()))
                        residual_terms.append(float(residual_fn(prediction, q_val[start:stop]).square().mean()))
                prediction_mse = float(np.mean(prediction_terms))
                residual_mse = float(np.mean(residual_terms))
                inferred = (float(metrics["best_val"]) - prediction_mse) / residual_mse
                head_norms = {name: float(state[name].norm()) for name in
                              ("rho_head.weight", "pi_head.weight", "beta_head.weight", "alpha")}
                rows.append({
                    "protocol": protocol, "activation": activation, "seed": seed,
                    "best_epoch": int(metrics["best_epoch"]),
                    "epochs_completed": int(metrics["epochs_completed"]),
                    "archived_best_val": float(metrics["best_val"]),
                    "replayed_validation_mse": prediction_mse,
                    "replayed_validation_residual_squared": residual_mse,
                    "inferred_validation_residual_weight": inferred,
                    "weight10_objective_difference": float(metrics["best_val"]) -
                        (prediction_mse + 10 * residual_mse),
                    "head_weight_norms": head_norms,
                    "checkpoint_sha256": sha(checkpoint_path),
                    "metrics_sha256": sha(metrics_path),
                })
    relu_main = [r for r in rows if r["protocol"] == "table3" and r["activation"] == "relu"]
    relu_h7 = [r for r in rows if r["protocol"] == "table9" and r["activation"] == "relu"]
    soft_main = [r for r in rows if r["protocol"] == "table3" and r["activation"] == "softplus"]
    soft_h7 = [r for r in rows if r["protocol"] == "table9" and r["activation"] == "softplus"]
    if (len(rows) != 12 or any(r["best_epoch"] != -1 for r in relu_main) or
            any(r["best_epoch"] < 390 for r in relu_h7) or
            any(abs(r["inferred_validation_residual_weight"] - 10) > 2e-4 for r in relu_h7) or
            any(r["head_weight_norms"]["rho_head.weight"] != 0 or
                r["head_weight_norms"]["pi_head.weight"] != 0 for r in relu_main + relu_h7 + soft_h7) or
            any(r["head_weight_norms"]["rho_head.weight"] <= 0 or
                r["head_weight_norms"]["pi_head.weight"] <= 0 for r in soft_main)):
        raise ValueError("Heat checkpoint configuration diagnosis does not match the immutable artifacts")
    result = {
        "status": "PASS_HEAT_CHECKPOINT_SELECTION_TERMS",
        "rows": rows,
        "source_hashes": sources,
        "audit_code_sha256": sha(Path(__file__)),
        "interpretation": {
            "table3_relu": "All three selected checkpoints are epoch -1 ridge initialization; rho/pi heads remain zero.",
            "table9_relu": "The saved validation objective equals prediction MSE plus 10 times squared Heat residual at each selected checkpoint; rho/pi heads remain zero.",
            "table3_softplus": "Rho/pi heads have nonzero trained weights in all three checkpoints, consistent with auxiliary supervision.",
            "table9_softplus": "Rho/pi heads remain zero in all three checkpoints, consistent with zero auxiliary loss.",
        },
        "boundary": "The validation-objective identity identifies an effective weight of 10 at the saved H7/ReLU checkpoints. Missing historical commands prevent proving every training step used that weight or ruling out other configuration differences.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.workspace, args.out)
    print(json.dumps({"status": result["status"], "heat_rows": len(result["rows"]),
                      "h7_relu_effective_weights": [r["inferred_validation_residual_weight"]
                          for r in result["rows"] if r["protocol"] == "table9" and r["activation"] == "relu"]}, indent=2))


if __name__ == "__main__":
    main()
