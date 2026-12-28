"""Validation-only alpha scan for already frozen V10 checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_e06_deeponet_h7 import sha


ALPHAS = (0.0, 0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


def run(root: Path, output: Path) -> dict:
    config = json.loads((root / "configs/g1_physics_regularized_v10.json").read_text())
    dataset_path = root / config["dataset"]
    geometry_path = root / config["geometry_targets"]
    training_audit_path = root / "audits/g1_physics_training_v10_verification.json"
    training_audit = json.loads(training_audit_path.read_text())
    if (training_audit["status"] != "PASS_G1_IEEE_V10_PHYSICS_TRAINING_VALIDATION_ONLY" or
            training_audit["independent_holdout_evaluated"] or
            training_audit["paper_faithful_result"]):
        raise ValueError("V10 training audit is not validation-only")
    with np.load(dataset_path, allow_pickle=False) as data:
        val = data["val"].astype(int)
        q = data["q"][val]
        z = data["z"][val]
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    with np.load(geometry_path, allow_pickle=False) as geometry:
        projector = geometry["projector"]
    x = (q - q_mean) / q_scale
    target = (z - z_mean) / z_scale
    system = make_system("ieee118_acpf")
    rows = []
    for seed in config["seeds"]:
        checkpoint = root / "rebuttal_runs/G1_PHYSICS_REGULARIZED_V10" / str(seed) / "checkpoint.pt"
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model = PaperFaithfulGANR(99, 180, projector, "relu", adapter_scale=.01)
        model.load_state_dict(payload["state_dict"], strict=True)
        model.double().eval()
        for alpha in ALPHAS:
            model.adapter_scale = alpha
            with torch.no_grad():
                prediction = np.concatenate([
                    model(torch.as_tensor(chunk, dtype=torch.float64)).numpy()
                    for chunk in np.array_split(x, math.ceil(len(x) / 256))])
            full = np.empty((len(q), 181), dtype=np.float64)
            full[:, retained] = prediction * z_scale + z_mean
            full[:, removed] = fixed
            residual = np.asarray([
                np.linalg.norm(system.residual(state, parameter)) /
                math.sqrt(system.state_dimension)
                for state, parameter in zip(full, q)])
            rows.append({"seed": seed, "alpha": alpha,
                         "validation_mse": float(np.mean((prediction - target) ** 2)),
                         "validation_residual": float(np.mean(residual)),
                         "checkpoint_sha256": sha(checkpoint)})
    summary = []
    for alpha in ALPHAS:
        group = [row for row in rows if row["alpha"] == alpha]
        summary.append({"alpha": alpha,
                        "mse_mean": float(np.mean([row["validation_mse"] for row in group])),
                        "residual_mean": float(np.mean([row["validation_residual"] for row in group])),
                        "mse_sample_sd": float(np.std([row["validation_mse"] for row in group], ddof=1)),
                        "residual_sample_sd": float(np.std([row["validation_residual"] for row in group], ddof=1)),
                        "mse_wins_vs_zero": sum(row["validation_mse"] < next(x for x in rows if x["seed"] == row["seed"] and x["alpha"] == 0)["validation_mse"] for row in group),
                        "residual_wins_vs_zero": sum(row["validation_residual"] < next(x for x in rows if x["seed"] == row["seed"] and x["alpha"] == 0)["validation_residual"] for row in group)})
    best_mse = min(summary, key=lambda row: row["mse_mean"])
    best_residual = min(summary, key=lambda row: row["residual_mean"])
    report = {"status": "GYPJ_V10_ALPHA_VALIDATION_SCAN_COMPLETE_HOLDOUT_UNREAD",
              "alphas": list(ALPHAS), "rows": rows, "summary": summary,
              "validation_selected_mse_alpha": best_mse["alpha"],
              "validation_selected_residual_alpha": best_residual["alpha"],
              "test_used": False, "holdout_used": False, "paper_faithful_result": False,
              "geometry_gate_certified": False,
              "source_hashes": {"dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "training_audit": sha(training_audit_path),
                                "code": sha(Path(__file__))},
              "scope": "Fixed-checkpoint alpha scan on original validation split only. Alpha is an inference intervention, not retraining; no holdout outcome was inspected."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "validation_selected_mse_alpha",
                       "validation_selected_residual_alpha")}, indent=2))


if __name__ == "__main__":
    main()
