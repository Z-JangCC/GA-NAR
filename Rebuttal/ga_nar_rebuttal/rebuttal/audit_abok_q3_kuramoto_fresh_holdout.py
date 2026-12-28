"""Evaluate frozen Kuramoto geometry and label models on a fresh holdout."""

from __future__ import annotations

import argparse
import json
import math
import statistics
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
    cfg_path = root / "configs/abok_q3_kuramoto_fresh_holdout_v1.json"
    cfg = json.loads(cfg_path.read_text())
    selection_path = root / cfg["geometry_selection_audit"]
    selection = json.loads(selection_path.read_text())
    if (cfg["protocol_id"] != "ABOK_Q3_KURAMOTO_FRESH_HOLDOUT_V1" or
            cfg["holdout_seed"] != 20261113 or cfg["holdout_count"] != 5000 or
            cfg["training_seeds"] != [0, 1, 2] or
            cfg["holdout_used_for_selection"] or
            cfg["eligible_for_original_q3_table"] or
            selection["status"] != "PASS_KURAMOTO_GATE_REFINEMENT_NINE_STRICT_REPLAYS" or
            selection["selected_gamma_init"] != cfg["selected_geometry_gamma_init"]):
        raise ValueError("Fresh-holdout lock or model selection differs")
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    if holdout.exists():
        with np.load(holdout, allow_pickle=False) as saved:
            q, z = saved["q"], saved["z"]
    else:
        q, z = _generate("kuramoto64", cfg["holdout_count"],
                         np.random.default_rng(cfg["holdout_seed"]))
        holdout.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(holdout, q=q, z=z)
    if q.shape != (5000, 63) or z.shape != (5000, 63):
        raise ValueError("Fresh holdout shape differs")
    old = {np.ascontiguousarray(row).tobytes() for row in raw["q"]}
    if any(np.ascontiguousarray(row).tobytes() in old for row in q):
        raise ValueError("Fresh holdout overlaps original split")
    system = make_system("kuramoto64")
    physical_target_residual = max(float(np.linalg.norm(system.residual(state, forcing)))
                                   for state, forcing in zip(z, q))
    if physical_target_residual > 1e-10:
        raise ValueError("Fresh holdout physics differs")
    x = ((q - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((z - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    records = []
    for seed in cfg["training_seeds"]:
        pair = {"seed": seed}
        for arm in ("G", "L"):
            folder = (root / "rebuttal_runs/ABOK_Q3_KURAMOTO_GATE_REFINE_V1/"
                      f"gamma-1/kuramoto64/legacy_n/{seed}" if arm == "G" else
                      root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/"
                      f"kuramoto64/capacity_warm_nplus/{seed}")
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            expected_protocol = (cfg["geometry_protocol"] if arm == "G" else
                                 cfg["label_protocol"])
            if (metrics["protocol"] != expected_protocol or
                    metrics["seed"] != seed or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["test_used_for_selection"]):
                raise ValueError(f"Frozen checkpoint differs: {arm}/{seed}")
            if arm == "G":
                model = LayerwiseGANAR(63, 63, projector, activation="relu",
                                       gamma_init=-1.0, anchor_features=False)
            else:
                model = GenericAblation(63, 63, np.eye(63), "relu",
                                        mode="capacity", correction_width=1887)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            with torch.no_grad():
                pred = np.concatenate([
                    model(torch.as_tensor(x[start:start + 256],
                                          dtype=torch.float64)).numpy()
                    for start in range(0, len(x), 256)])
            physical = pred * raw["z_scale"] + raw["z_mean"]
            residuals = np.asarray([
                np.linalg.norm(system.residual(state, forcing)) /
                math.sqrt(system.state_dimension)
                for state, forcing in zip(physical, q)])
            pair[f"{arm.lower()}_mse"] = float(np.mean((pred - y) ** 2))
            pair[f"{arm.lower()}_residual"] = float(np.mean(residuals))
            pair[f"{arm.lower()}_residual_sample_sd"] = float(np.std(residuals, ddof=1))
            pair[f"{arm.lower()}_train_sec"] = metrics["training_wall_sec"]
            pair[f"{arm.lower()}_checkpoint_sha256"] = sha(checkpoint)
        pair["paired_mse_gain_pct"] = 100 * (1 - pair["g_mse"] / pair["l_mse"])
        pair["paired_residual_gain_pct"] = 100 * (
            1 - pair["g_residual"] / pair["l_residual"])
        records.append(pair)
    gains = [row["paired_residual_gain_pct"] for row in records]
    result = {"status": "PASS_KURAMOTO_FRESH_HOLDOUT_THREE_PAIRED_CHECKPOINTS",
              "protocol_id": cfg["protocol_id"],
              "holdout_count": len(q), "holdout_seed": cfg["holdout_seed"],
              "max_exact_label_residual": physical_target_residual,
              "records": records,
              "paired_residual_gain_pct_mean": statistics.mean(gains),
              "paired_residual_gain_pct_sample_sd": statistics.stdev(gains),
              "residual_seed_wins": sum(gain > 0 for gain in gains),
              "geometry_stage_sec_mean": 180.62760666757822 +
                  statistics.mean(row["g_train_sec"] for row in records),
              "label_stage_sec_mean": 180.26326107420027 +
                  statistics.mean(row["l_train_sec"] for row in records),
              "holdout_used_for_selection": False,
              "eligible_for_original_q3_table": False,
              "source_sha256": {"config": sha(cfg_path),
                                "selection": sha(selection_path),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "holdout": sha(holdout),
                                "code": sha(Path(__file__))}}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join([
        "# ABok Q3 Kuramoto: new independent 5,000-case holdout", "",
        "The geometry model (gamma -1, physics weight 1) was chosen on the",
        "original validation split before this holdout was generated. G and L",
        "are the frozen selected geometry and original full-pool label checkpoints.",
        "No holdout case is used for training or selection.", "",
        "| Seed | G/L standardized MSE | G/L physical residual | Paired G residual gain % |",
        "|---|---:|---:|---:|",
        *["| " + " | ".join((str(row["seed"]),
            f"{row['g_mse']:.6g}/{row['l_mse']:.6g}",
            f"{row['g_residual']:.6g}/{row['l_residual']:.6g}",
            f"{row['paired_residual_gain_pct']:.3f}")) + " |"
          for row in records], "",
        f"Mean paired residual gain: {statistics.mean(gains):.2f}"
        f"±{statistics.stdev(gains):.2f}%; wins {result['residual_seed_wins']}/3.",
        f"Stage time G/L: {result['geometry_stage_sec_mean']:.2f}/"
        f"{result['label_stage_sec_mean']:.2f} s, excluding shared PM training.",
        "This is a new physics-loss protocol; original Q3 remains unchanged.", ""]))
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
