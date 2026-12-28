"""Evaluate the prelocked V3/V4 DeepONet controls on the new solver holdout."""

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


V3 = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
V4 = ROOT / "configs/gypj_e06_ieee_capacity_controls_locked_v4.json"
HOLDOUT = ROOT / "configs/gypj_e06_ieee_capacity_holdout_locked_v4.json"
LABELS = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_CAPACITY_HOLDOUT_V4/labels.npz"
V3_TRAIN = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_LOWLABEL_CENTERS_V3"
V4_TRAIN = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_CAPACITY_CONTROLS_V4"
MODES = ("original", "physics", "true_projector_no_aux", "random_projector_no_aux")


def source(mode: str):
    return (V3, V3_TRAIN) if mode in ("original", "physics") else (V4, V4_TRAIN)


def network_mode(mode: str):
    return {"true_projector_no_aux": "physics",
            "random_projector_no_aux": "generic"}.get(mode, mode)


def check_sources():
    v3, v4 = json.loads(V3.read_text()), json.loads(V4.read_text())
    holdout = json.loads(HOLDOUT.read_text())
    quality = json.loads(LABELS.with_name("label_quality.json").read_text())
    if (v3["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            v4["status"] != "LOCKED_E06_IEEE_LOWLABEL_NO_AUX_CAPACITY_V4" or
            v4["parent_v3_manifest_sha256"] != sha(V3) or
            v3["source_hashes"]["indices"] != v4["source_hashes"]["indices"] or
            v4["config"]["lambda_rho"] != 0 or v4["config"]["lambda_pi"] != 0 or
            v3["jobs"] != v4["jobs"] or
            holdout["status"] != "LOCKED_IEEE_NO_AUX_CAPACITY_HOLDOUT_UNEVALUATED" or
            quality["status"] != "LOWLABEL_REAL_SOLVER_LABELS_VERIFIED_UNEVALUATED" or
            quality["manifest_sha256"] != sha(HOLDOUT) or
            quality["labels_sha256"] != sha(LABELS) or
            quality["model_evaluation_started"] or
            any(quality["exact_input_overlaps"].values())):
        raise ValueError("V3/V4 cohort or independent holdout differs from prelock")
    raw, _, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    for manifest in (v3, v4):
        if (manifest["source_hashes"]["dataset"] != sha(dataset) or
                manifest["source_hashes"]["geometry"] != sha(geometry)):
            raise ValueError("training sources changed")
    return raw, projector


def evaluate(output: Path):
    if output.exists():
        raise FileExistsError(output)
    raw, projector = check_sources()
    with np.load(LABELS, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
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
            manifest, training = source(mode)
            folder = training / mode / str(seed)
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            if (metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["manifest_sha256"] != sha(manifest) or
                    metrics["test_or_holdout_used_for_selection"]):
                raise ValueError(f"checkpoint differs from training manifest: {mode}/{seed}")
            network = make_network("ieee118_acpf", network_mode(mode), seed, raw, projector)
            network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                               weights_only=False)["state_dict"], strict=True)
            network.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    network(torch.as_tensor(part, dtype=torch.float64)).numpy()
                    for part in np.array_split(x, math.ceil(len(x) / 256))])
            state = np.empty((len(q), z.shape[1]), dtype=np.float64)
            state[:, retained] = prediction * raw["z_scale"] + raw["z_mean"]
            state[:, removed] = fixed
            residual = np.asarray([
                np.linalg.norm(physical.residual(estimate, parameter)) /
                math.sqrt(physical.state_dimension)
                for estimate, parameter in zip(state, q)])
            folder_out = output / mode / str(seed)
            folder_out.mkdir(parents=True)
            vectors = folder_out / "vectors.npz"
            np.savez_compressed(vectors, prediction_std=prediction,
                                physical_prediction=state, residual_per_sample=residual)
            rows.append({"mode": mode, "seed": seed,
                         "standardized_mse": float(np.mean((prediction - target) ** 2)),
                         "physical_residual_mean": float(residual.mean()),
                         "trainable_parameters": metrics["trainable_parameters"],
                         "best_validation_mse": metrics["best_validation_mse"],
                         "best_epoch": metrics["best_epoch"],
                         "checkpoint_sha256": sha(checkpoint),
                         "vectors_sha256": sha(vectors)})
    summaries = {}
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        summaries[mode] = {
            "mse_mean": statistics.mean(r["standardized_mse"] for r in group),
            "mse_sample_sd": statistics.stdev(r["standardized_mse"] for r in group),
            "residual_mean": statistics.mean(r["physical_residual_mean"] for r in group),
            "trainable_parameters": group[0]["trainable_parameters"]}
    paired = []
    for seed in (0, 1, 2):
        cohort = {r["mode"]: r for r in rows if r["seed"] == seed}
        paired.append({"seed": seed, **{
            f"physics_minus_{mode}_mse": cohort["physics"]["standardized_mse"] - cohort[mode]["standardized_mse"]
            for mode in MODES if mode != "physics"}})
    report = {"status": "E06_IEEE_CAPACITY_V4_HOLDOUT_EVALUATED_EXPLORATORY",
              "holdout_count": len(q), "rows": rows, "summaries": summaries,
              "paired": paired, "test_or_holdout_used_for_selection": False,
              "geometry_gate_certified": False,
              "source_hashes": {"v3_manifest": sha(V3), "v4_manifest": sha(V4),
                                "holdout_manifest": sha(HOLDOUT), "labels": sha(LABELS),
                                "quality": sha(LABELS.with_name("label_quality.json")),
                                "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.out.resolve())
    print(json.dumps({"status": report["status"], "summaries": report["summaries"],
                      "paired": report["paired"]}, indent=2))


if __name__ == "__main__":
    main()
