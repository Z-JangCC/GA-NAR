"""Symmetrically calibrate Kuramoto G/L on validation, then test fresh cases."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from ganar.data.dataset import _generate
from ganar.systems import make_system
from ganar_lw_independent.models.ablation import GenericAblation
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from rebuttal.run_abok_q3_kuramoto_symmetric_calibration import sha


def run(root: Path, workspace: Path, holdout: Path, output: Path,
        report: Path) -> dict:
    root, workspace, holdout, output, report = (p.resolve() for p in
                                               (root, workspace, holdout,
                                                output, report))
    torch.set_num_threads(1)
    config_path = root / "configs/abok_q3_kuramoto_shared_scale_v1.json"
    cfg = json.loads(config_path.read_text())
    if (cfg["protocol_id"] != "ABOK_Q3_KURAMOTO_SHARED_SCALE_V1" or
            cfg["source_protocol"] != "ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2" or
            cfg["training_seeds"] != [0, 1, 2] or
            (cfg["scale_grid_start"], cfg["scale_grid_stop"],
             cfg["scale_grid_step"]) != (0.8, 1.2, 0.01) or
            cfg["validation_mse_tolerance"] != 1.1 or
            not cfg["same_rule_both_arms"] or
            cfg["holdout_used_for_selection"] or
            cfg["eligible_for_original_q3_table"]):
        raise ValueError("Shared scale protocol differs")
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    system = make_system("kuramoto64")
    scales = np.round(np.arange(80, 121) / 100, 2)
    adjacency = system.A[:63]

    def predict(model, forcing):
        x = ((forcing - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
        with torch.no_grad():
            standardized = np.concatenate([
                model(torch.as_tensor(x[start:start + 256],
                                      dtype=torch.float64)).numpy()
                for start in range(0, len(x), 256)])
        return standardized * raw["z_scale"] + raw["z_mean"]

    def score(prediction, forcing, target):
        mse = float(np.mean(((prediction - target) / raw["z_scale"]) ** 2))
        theta = np.pad(prediction, ((0, 0), (0, 1)))
        difference = theta[:, :63, None] - theta[:, None, :]
        residual_vectors = forcing - np.sum(adjacency[None] *
                                            np.sin(difference), axis=2)
        residual = float(np.mean(np.linalg.norm(residual_vectors, axis=1) /
                                 math.sqrt(system.state_dimension)))
        return mse, residual

    val_ids = raw["val"].astype(int)
    val_q, val_z = raw["q"][val_ids], raw["z"][val_ids]
    selected = []
    models = {}
    for seed in cfg["training_seeds"]:
        for arm, variant in (("G", "legacy_n"), ("L", "capacity_warm_nplus")):
            folder = (root / "rebuttal_runs" / cfg["source_protocol"] /
                      "kuramoto64" / variant / str(seed))
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            if (metrics["protocol"] != cfg["source_protocol"] or
                    metrics["seed"] != seed or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["test_used_for_selection"]):
                raise ValueError(f"Source checkpoint differs: {arm}/{seed}")
            if arm == "G":
                model = LayerwiseGANAR(63, 63, projector, activation="relu",
                                       gamma_init=-8.0, anchor_features=False)
            else:
                model = GenericAblation(63, 63, np.eye(63), "relu",
                                        mode="capacity", correction_width=1887)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            models[seed, arm] = model
            started = time.perf_counter()
            val_prediction = predict(model, val_q)
            baseline_mse, baseline_residual = score(val_prediction, val_q, val_z)
            candidates = []
            for scale in scales:
                mse, residual = score(scale * val_prediction, val_q, val_z)
                candidates.append({"scale": float(scale), "mse": mse,
                                   "residual": residual})
            feasible = [row for row in candidates if row["mse"] <=
                        cfg["validation_mse_tolerance"] * baseline_mse]
            if not feasible:
                raise ValueError(f"No scale satisfies validation MSE: {arm}/{seed}")
            choice = min(feasible, key=lambda row: (row["residual"], row["mse"]))
            selected.append({"seed": seed, "arm": arm,
                             "scale": choice["scale"],
                             "validation_mse": choice["mse"],
                             "validation_residual": choice["residual"],
                             "unscaled_validation_mse": baseline_mse,
                             "unscaled_validation_residual": baseline_residual,
                             "calibration_sec": time.perf_counter() - started,
                             "checkpoint_sha256": sha(checkpoint)})

    # The holdout is generated only after all six scales are fixed.
    if holdout.exists():
        with np.load(holdout, allow_pickle=False) as saved:
            q, z = saved["q"], saved["z"]
    else:
        q, z = _generate("kuramoto64", cfg["holdout_count"],
                         np.random.default_rng(cfg["holdout_seed"]))
        holdout.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(holdout, q=q, z=z)
    if q.shape != (5000, 63) or z.shape != (5000, 63):
        raise ValueError("Fresh shared-scale holdout shape differs")
    original = {np.ascontiguousarray(row).tobytes() for row in raw["q"]}
    if any(np.ascontiguousarray(row).tobytes() in original for row in q):
        raise ValueError("Fresh shared-scale holdout overlaps original split")
    if max(float(np.linalg.norm(system.residual(state, force)))
           for state, force in zip(z, q)) > 1e-10:
        raise ValueError("Fresh shared-scale physical labels differ")
    records = []
    for seed in cfg["training_seeds"]:
        pair = {"seed": seed}
        for arm in ("G", "L"):
            selection = next(item for item in selected if item["seed"] == seed and
                             item["arm"] == arm)
            physical = predict(models[seed, arm], q)
            original_mse, original_residual = score(physical, q, z)
            mse, residual = score(selection["scale"] * physical, q, z)
            pair[f"{arm.lower()}_scale"] = selection["scale"]
            pair[f"{arm.lower()}_mse"] = mse
            pair[f"{arm.lower()}_residual"] = residual
            pair[f"{arm.lower()}_unscaled_mse"] = original_mse
            pair[f"{arm.lower()}_unscaled_residual"] = original_residual
            pair[f"{arm.lower()}_calibration_sec"] = selection["calibration_sec"]
        pair["paired_mse_gain_pct"] = 100 * (
            1 - pair["g_mse"] / pair["l_mse"])
        pair["paired_residual_gain_pct"] = 100 * (
            1 - pair["g_residual"] / pair["l_residual"])
        records.append(pair)
    gains = [row["paired_residual_gain_pct"] for row in records]
    result = {"status": "PASS_SHARED_SCALE_VALIDATION_SELECTION_FRESH_HOLDOUT",
              "protocol_id": cfg["protocol_id"],
              "selected": selected, "records": records,
              "paired_residual_gain_pct_mean": statistics.mean(gains),
              "paired_residual_gain_pct_sample_sd": statistics.stdev(gains),
              "residual_seed_wins": sum(gain > 0 for gain in gains),
              "holdout_used_for_selection": False,
              "eligible_for_original_q3_table": False,
              "source_sha256": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "holdout": sha(holdout),
                                "code": sha(Path(__file__))}}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join([
        "# ABok Q3 Kuramoto: symmetric validation-only output scaling", "",
        "Both original Q3 arms receive the identical scalar-calibration rule.",
        "Each arm and seed selects its own scale on the original validation",
        "split, with a 10% validation-MSE tolerance. A fresh 5,000-case holdout",
        "was generated after all scales were fixed. No equation solve is added",
        "at inference; each model output is multiplied by one scalar.", "",
        "| Seed | Scale G/L | Calibrated MSE G/L | Calibrated residual G/L | Paired G residual gain % |",
        "|---|---:|---:|---:|---:|",
        *["| " + " | ".join((str(row["seed"]),
            f"{row['g_scale']:.2f}/{row['l_scale']:.2f}",
            f"{row['g_mse']:.6g}/{row['l_mse']:.6g}",
            f"{row['g_residual']:.6g}/{row['l_residual']:.6g}",
            f"{row['paired_residual_gain_pct']:.3f}")) + " |"
          for row in records], "",
        f"Mean paired residual gain: {statistics.mean(gains):.2f}"
        f"±{statistics.stdev(gains):.2f}%; wins {result['residual_seed_wins']}/3.",
        "The complete selected scales and calibration times are in the audit.",
        "This is a new symmetrically calibrated protocol; the original Q3",
        "table remains tied to its uncalibrated checkpoint outputs.", ""]))
    result["source_sha256"]["report"] = sha(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "workspace", "holdout", "out", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.workspace, args.holdout, args.out, args.report)
    print(json.dumps({"status": result["status"],
                      "paired_residual_gain_pct_mean":
                      result["paired_residual_gain_pct_mean"],
                      "residual_seed_wins": result["residual_seed_wins"]}))


if __name__ == "__main__":
    main()
