"""Evaluate validation-selected physical/random adapter scales on new data."""
from __future__ import annotations
import argparse
import json
import math
import statistics
from pathlib import Path
import numpy as np
import torch
from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT, make_network, sha, system_arrays
from rebuttal.scan_e06_ieee_scale_v17 import LOCK, PHYSICAL_TRAIN, RANDOM_TRAIN, V3, V14

SCAN = ROOT / "audits/gypj_e06_ieee_scale_v17_validation_scan.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_scale_scan_holdout_locked_v17.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_SCALE_HOLDOUT_V17/labels.npz"
ORIGINAL_TRAIN = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_CENTERS_V3/original"
MODES = ("original", "physical", "aligned_random")

def source(mode, seed):
    if mode == "original":
        return V3, ORIGINAL_TRAIN / str(seed)
    if mode == "physical":
        return V3, PHYSICAL_TRAIN / str(seed)
    return V14, RANDOM_TRAIN / str(seed)

def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    lock = json.loads(LOCK.read_text())
    scan = json.loads(SCAN.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    quality = json.loads(LABELS.with_name("label_quality.json").read_text())
    if (lock["status"] != "LOCKED_E06_IEEE_SCALE_SCAN_V17_BEFORE_VALIDATION" or
            scan["status"] != "PASS_E06_IEEE_SCALE_V17_VALIDATION_SCAN_HOLDOUT_UNREAD" or
            scan["source_hashes"]["lock"] != sha(LOCK) or
            scan["test_or_holdout_used_for_selection"] or
            holdout["status"] != "LOCKED_E06_IEEE_SCALE_V17_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(LOCK) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("scale holdout evidence chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    with np.load(LABELS, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    retained = raw["retained_output_indices"].astype(int)
    removed = raw["removed_output_indices"].astype(int)
    fixed = raw["fixed_output_values"]
    x = (q - raw["q_mean"]) / raw["q_scale"]
    target = (z[:, retained] - raw["z_mean"]) / raw["z_scale"]
    physical = make_system("ieee118_acpf")
    output.mkdir(parents=True)
    rows = []
    for seed in (0, 1, 2):
        for mode in MODES:
            manifest, folder = source(mode, seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["manifest_sha256"] != sha(manifest) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"scale checkpoint binding differs: {mode}/{seed}")
            network = make_network("ieee118_acpf", "original" if mode == "original" else
                                   "physics" if mode == "physical" else "generic",
                                   seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
            scale = 0.0 if mode == "original" else scan["selected"][mode]["scale"]
            if mode != "original":
                network.modulator.adapter_scale = scale
            network.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([network(torch.as_tensor(part, dtype=torch.float64)).numpy()
                                             for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = np.empty((len(q), z.shape[1]), dtype=np.float64)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
            state[:, removed] = fixed
            residual = np.asarray([np.linalg.norm(physical.residual(value, parameter)) /
                                   math.sqrt(physical.state_dimension)
                                   for value, parameter in zip(state, q)])
            folder_out = output / mode / str(seed)
            folder_out.mkdir(parents=True)
            vectors = folder_out / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"mode": mode, "seed": seed, "adapter_scale": scale,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors)})
    summaries = {}
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        summaries[mode] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                           "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
                           "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                           "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                           "trainable_parameters": group[0]["trainable_parameters"],
                           "selected_adapter_scale": group[0]["adapter_scale"]}
    paired = []
    for seed in (0, 1, 2):
        group = {row["mode"]: row for row in rows if row["seed"] == seed}
        paired.append({"seed": seed,
                       "physical_minus_random_mse": group["physical"]["standardized_mse"] - group["aligned_random"]["standardized_mse"],
                       "physical_minus_random_residual": group["physical"]["physical_residual_mean"] - group["aligned_random"]["physical_residual_mean"]})
    report = {"status": "E06_IEEE_SCALE_V17_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries, "paired": paired,
              "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "source_hashes": {"lock": sha(LOCK), "scan": sha(SCAN),
                                "holdout": sha(HOLDOUT), "labels": sha(LABELS),
                                "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.out.resolve())
    print(json.dumps({"status": result["status"], "summaries": result["summaries"],
                      "paired": result["paired"]}, indent=2))

if __name__ == "__main__":
    main()
