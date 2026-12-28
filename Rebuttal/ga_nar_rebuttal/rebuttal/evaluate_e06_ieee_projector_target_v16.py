"""Evaluate all four projector/target cells on one new IEEE holdout."""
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

LOCK = ROOT / "configs/gypj_e06_ieee_projector_target_factorial_locked_v16.json"
V3 = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
V14 = ROOT / "configs/gypj_e06_ieee_aligned_random_training_locked_v14.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_projector_target_holdout_locked_v16.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_PROJECTOR_TARGET_HOLDOUT_V16/labels.npz"
VALIDATION = ROOT / "audits/gypj_e06_ieee_projector_target_v16_training_verification.json"
V3_VALIDATION = ROOT / "audits/gypj_e06_ieee_lowlabel_v3_training_verification.json"
V14_VALIDATION = ROOT / "audits/gypj_e06_ieee_aligned_random_v14_training_verification.json"
TRAINING = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_PROJECTOR_TARGET_V16"
BASE = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_CENTERS_V3"
RANDOM = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_V14"
MODES = ("original", "physical_projector_physical_targets",
         "physical_projector_random_targets", "random_projector_physical_targets",
         "random_projector_random_targets")

def source(mode, seed):
    if mode == "original":
        return V3, BASE / "original" / str(seed)
    if mode == "physical_projector_physical_targets":
        return V3, BASE / "physics" / str(seed)
    if mode == "random_projector_random_targets":
        return V14, RANDOM / "aligned_random" / str(seed)
    return LOCK, TRAINING / mode / str(seed)

def model(mode, seed, raw, projector):
    variant = ("original" if mode == "original" else
               "physics" if mode.startswith("physical_") else "generic")
    return make_network("ieee118_acpf", variant, seed, raw, projector)

def evaluate(output):
    if output.exists():
        raise FileExistsError(output)
    lock = json.loads(LOCK.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    quality = json.loads(LABELS.with_name("label_quality.json").read_text())
    audits = [json.loads(path.read_text()) for path in (VALIDATION, V3_VALIDATION, V14_VALIDATION)]
    if (lock["status"] != "LOCKED_E06_IEEE_PROJECTOR_TARGET_FACTORIAL_V16" or
            holdout["status"] != "LOCKED_E06_IEEE_PROJECTOR_TARGET_HOLDOUT_UNEVALUATED" or
            holdout["source_hashes"]["training_lock"] != sha(LOCK) or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            any(quality["exact_input_overlaps"].values()) or
            audits[0]["status"] != "PASS_E06_IEEE_PROJECTOR_TARGET_V16_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            audits[0]["source_hashes"]["manifest"] != sha(LOCK) or
            audits[1]["status"] != "PASS_E06_IEEE_LOWLABEL_VALIDATION_REPLAY_HOLDOUT_UNREAD" or
            audits[2]["status"] != "PASS_E06_IEEE_ALIGNED_RANDOM_V14_VALIDATION_REPLAY_HOLDOUT_UNREAD"):
        raise ValueError("factorial holdout evidence chain differs")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if lock["source_hashes"]["dataset"] != sha(dataset) or lock["source_hashes"]["geometry"] != sha(geometry):
        raise ValueError("physical source changed")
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
        prior_job, = (item for item in lock["v16_jobs"] if item["seed"] == seed)
        for mode in MODES:
            manifest_file, folder = source(mode, seed)
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["manifest_sha256"] != sha(manifest_file) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"factorial checkpoint differs: {mode}/{seed}")
            expected_key = ("original_checkpoint_sha256" if mode == "original" else
                            "physical_physical_checkpoint_sha256" if mode == "physical_projector_physical_targets" else
                            "random_random_checkpoint_sha256" if mode == "random_projector_random_targets" else None)
            if expected_key and prior_job[expected_key] != sha(checkpoint):
                raise ValueError(f"reused checkpoint changed: {mode}/{seed}")
            network = model(mode, seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"], strict=True)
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
            rows.append({"mode": mode, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "training_wall_sec": metrics["training_wall_sec"],
                         "checkpoint_sha256": sha(checkpoint), "vectors_sha256": sha(vectors)})
    summaries = {}
    for mode in MODES:
        group = [row for row in rows if row["mode"] == mode]
        summaries[mode] = {"mse_mean": statistics.mean(row["standardized_mse"] for row in group),
                           "mse_sample_sd": statistics.stdev(row["standardized_mse"] for row in group),
                           "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                           "residual_sample_sd": statistics.stdev(row["physical_residual_mean"] for row in group),
                           "trainable_parameters": group[0]["trainable_parameters"]}
    paired = []
    for seed in (0, 1, 2):
        g = {row["mode"]: row for row in rows if row["seed"] == seed}
        pp, pr, rp, rr = [g[mode]["standardized_mse"] for mode in MODES[1:]]
        paired.append({"seed": seed,
                       "projector_effect_with_physical_targets": pp - rp,
                       "projector_effect_with_random_targets": pr - rr,
                       "target_effect_with_physical_projector": pp - pr,
                       "target_effect_with_random_projector": rp - rr,
                       "interaction": (pp - rp) - (pr - rr)})
    report = {"status": "E06_IEEE_PROJECTOR_TARGET_V16_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries, "paired": paired,
              "test_or_holdout_used_for_selection": False, "geometry_gate_certified": False,
              "source_hashes": {"manifest": sha(LOCK), "holdout": sha(HOLDOUT),
                                "labels": sha(LABELS), "validation": sha(VALIDATION),
                                "v3_validation": sha(V3_VALIDATION),
                                "v14_validation": sha(V14_VALIDATION),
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
