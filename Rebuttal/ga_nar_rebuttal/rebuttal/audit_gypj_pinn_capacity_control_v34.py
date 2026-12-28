"""Replay the capacity-matched no-geometry PINN control on both frozen holdouts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_gypj_pinn_capacity_control_v34 import (
    CONFIG, LOCK, PARENT, backbone_state, model, targets,
)

CAPACITY_RUN = ROOT / "rebuttal_runs/E06_GYPJ_PINN_CAPACITY_CONTROL_V34"
HOLDOUTS = (
    ("V22", ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_HOLDOUT_V22/labels.npz",
     ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_EVAL_V22/summary.json"),
    ("V23", ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_CONFIRM_HOLDOUT_V23/labels.npz",
     ROOT / "rebuttal_runs/E06_GYPJ_PINN_EXACT_RANK5_CONFIRM_EVAL_V23/summary.json"),
)


def eval_holdout(name: str, labels_path: Path, reference_path: Path):
    lock = json.loads(LOCK.read_text())
    reference = json.loads(reference_path.read_text())
    raw, _, _, _, legacy_projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(labels_path, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    rows = []
    for seed in (0, 1, 2):
        folder = CAPACITY_RUN / "capacity_matched_no_geometry" / str(seed)
        metrics = json.loads((folder / "metrics.json").read_text())
        checkpoint_file = folder / "checkpoint.pt"
        if (metrics["manifest_sha256"] != sha(LOCK) or
                metrics["checkpoint_sha256"] != sha(checkpoint_file) or
                metrics["trainable_parameters"] != 429881 or
                metrics["extra_residual_calls"] != 16000):
            raise ValueError(f"capacity control artifact mismatch: {name}/{seed}")
        projector = targets("capacity_matched_no_geometry", seed)[4]
        net = model("capacity_matched_no_geometry", seed, projector, lock["config"]["adapter_scale"])
        net.load_state_dict(torch.load(checkpoint_file, map_location="cpu", weights_only=False)["state_dict"], strict=True)
        net.double().eval()
        with torch.no_grad():
            prediction = np.concatenate([
                net(torch.as_tensor(part, dtype=torch.float64)).numpy()
                for part in np.array_split(x, math.ceil(len(x) / 256))])
        state = np.empty_like(z)
        state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
        state[:, removed] = raw["fixed_output_values"]
        residual = np.asarray([
            np.linalg.norm(physical.residual(value, parameter)) / math.sqrt(physical.state_dimension)
            for value, parameter in zip(state, q)
        ])
        rows.append({
            "holdout": name, "seed": seed,
            "mode": "capacity_matched_no_geometry",
            "standardized_mse": float(np.mean((prediction - target) ** 2)),
            "physical_residual_mean": float(residual.mean()),
            "trainable_parameters": metrics["trainable_parameters"],
            "extra_residual_calls": metrics["extra_residual_calls"],
            "checkpoint_sha256": sha(checkpoint_file),
        })
    ref_rows = {(row["mode"], row["seed"]): row for row in reference["rows"]}
    for row in rows:
        physical_row = ref_rows[("physical_exact5", row["seed"])]
        random_row = ref_rows[("random_exact5", row["seed"])]
        row["physical_minus_capacity_mse"] = physical_row["standardized_mse"] - row["standardized_mse"]
        row["physical_minus_capacity_residual"] = physical_row["physical_residual_mean"] - row["physical_residual_mean"]
        row["physical_beats_capacity_mse"] = row["physical_minus_capacity_mse"] < 0
        row["physical_beats_capacity_residual"] = row["physical_minus_capacity_residual"] < 0
        row["capacity_mse"] = row["standardized_mse"]
        row["reference_physical_mse"] = physical_row["standardized_mse"]
        row["reference_random_mse"] = random_row["standardized_mse"]
    return rows


def audit(output: Path):
    if output.exists():
        raise FileExistsError(output)
    all_rows = []
    for name, labels, reference in HOLDOUTS:
        all_rows.extend(eval_holdout(name, labels, reference))
    paired = {}
    for row in all_rows:
        paired.setdefault(row["holdout"], []).append(row)
    summary = {}
    for holdout, rows in paired.items():
        summary[holdout] = {
            "capacity_mse_mean": float(np.mean([r["standardized_mse"] for r in rows])),
            "physical_mse_mean": float(np.mean([r["reference_physical_mse"] for r in rows])),
            "random_mse_mean": float(np.mean([r["reference_random_mse"] for r in rows])),
            "physical_beats_capacity_mse_wins": int(sum(r["physical_beats_capacity_mse"] for r in rows)),
            "physical_beats_capacity_residual_wins": int(sum(r["physical_beats_capacity_residual"] for r in rows)),
            "parameter_count_capacity": 429881,
            "parameter_count_physical": 429881,
            "residual_calls_capacity": 16000,
        }
    result = {
        "status": "PASS_GYPJ_PINN_CAPACITY_MATCHED_NO_GEOMETRY_V34_HOLDOUT_REPLAY",
        "rows": all_rows,
        "summary": summary,
        "physical_vs_capacity_mse_wins_per_holdout": [summary["V22"]["physical_beats_capacity_mse_wins"], summary["V23"]["physical_beats_capacity_mse_wins"]],
        "physical_vs_capacity_residual_wins_per_holdout": [summary["V22"]["physical_beats_capacity_residual_wins"], summary["V23"]["physical_beats_capacity_residual_wins"]],
        "source_hashes": {
            "config": sha(CONFIG), "lock": sha(LOCK), "parent": sha(PARENT),
            "runner": sha(ROOT / "rebuttal/run_gypj_pinn_capacity_control_v34.py"),
            "auditor": sha(Path(__file__)),
            "holdout_v22_labels": sha(HOLDOUTS[0][1]),
            "holdout_v22_reference": sha(HOLDOUTS[0][2]),
            "holdout_v23_labels": sha(HOLDOUTS[1][1]),
            "holdout_v23_reference": sha(HOLDOUTS[1][2]),
        },
        "test_or_holdout_used_for_selection": False,
        "submitted_appendix_j_certified": False,
        "claim_scope": "Capacity-matched no-geometry control isolates physical geometry supervision from added PINN adapter capacity; it does not certify Appendix J or cross-system SOTA.",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.out.resolve())
    print(json.dumps({"status": result["status"], "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
