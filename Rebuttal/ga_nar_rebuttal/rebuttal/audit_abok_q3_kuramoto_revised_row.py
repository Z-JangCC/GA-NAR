"""Bind the revised Kuramoto Q3 row to sequential checkpoints and fresh cases."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.ablation import GenericAblation
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from rebuttal.run_abok_q3_kuramoto_symmetric_calibration import sha


def run(root: Path, workspace: Path, output: Path, report: Path) -> dict:
    root, workspace, output, report = (p.resolve() for p in
                                       (root, workspace, output, report))
    torch.set_num_threads(1)
    cfg_path = root / "configs/abok_q3_kuramoto_revised_row_v1.json"
    cfg = json.loads(cfg_path.read_text())
    holdout_path = root / cfg["independent_holdout"]
    holdout_audit_path = root / cfg["holdout_audit"]
    timing_path = root / cfg["sequential_timing_audit"]
    selection_path = root / cfg["selection_audit"]
    q3_path = root / cfg["original_q3_source"]
    original_audit_path = root / cfg["original_q3_pair_audit"]
    holdout_audit = json.loads(holdout_audit_path.read_text())
    timing = json.loads(timing_path.read_text())
    selection = json.loads(selection_path.read_text())
    q3 = json.loads(q3_path.read_text())
    original = json.loads(original_audit_path.read_text())
    if (cfg["protocol_id"] != "ABOK_Q3_KURAMOTO_REVISED_ROW_V1" or
            cfg["train_seeds"] != [0, 1, 2] or cfg["holdout_count"] != 5000 or
            cfg["geometry_gamma_init"] != -1.0 or
            cfg["geometry_physics_weight"] != 1.0 or
            cfg["geometry_learning_rate"] != 0.001 or
            not cfg["revised_row_authorized"] or
            not cfg["original_result_retained_in_supplement"] or
            cfg["holdout_used_for_selection"] or
            selection["selected_gamma_init"] != -1.0 or
            selection["test_used_for_selection"] or
            timing["status"] != "PASS_SIX_KURAMOTO_SEQUENTIAL_TIMING_CHECKPOINT_REPLAYS" or
            holdout_audit["status"] != "PASS_KURAMOTO_FRESH_HOLDOUT_THREE_PAIRED_CHECKPOINTS" or
            holdout_audit["source_sha256"]["holdout"] != sha(holdout_path) or
            q3["status"] != "PASS_ALL_EXTRA_LABELS_TRAINED_THREE_SYSTEMS_NINE_SEEDS"):
        raise ValueError("Revised Kuramoto row source differs")
    original_pair = next(row for row in original["q3_paired_systems"]
                         if row["system"] == "kuramoto64")
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    with np.load(holdout_path, allow_pickle=False) as saved:
        forcing, target = saved["q"], saved["z"]
    if forcing.shape != (5000, 63) or target.shape != (5000, 63):
        raise ValueError("Revised holdout shape differs")
    x = ((forcing - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    standardized_target = ((target - raw["z_mean"]) /
                           raw["z_scale"]).astype(np.float32)
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    system = make_system("kuramoto64")
    reference = {(row["seed"]): row for row in holdout_audit["records"]}
    timing_rows = {row["seed"]: row for row in timing["rows"]}
    rows = []
    for seed in cfg["train_seeds"]:
        pair = {"seed": seed}
        for arm, protocol, variant in (
                ("g", cfg["geometry_model_protocol"], "legacy_n"),
                ("l", cfg["label_model_protocol"], "capacity_warm_nplus")):
            folder = (root / "rebuttal_runs" / protocol / "kuramoto64" /
                      variant / str(seed))
            checkpoint = folder / "checkpoint.pt"
            metrics = json.loads((folder / "metrics.json").read_text())
            if (metrics["protocol"] != protocol or metrics["seed"] != seed or
                    metrics["variant"] != variant or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_used_for_selection"]):
                raise ValueError(f"Revised checkpoint source differs: {arm}/{seed}")
            if arm == "g":
                if (metrics["gamma_init"] != -1.0 or
                        metrics["physics_weight"] != 1.0 or
                        metrics["learning_rate"] != 0.001 or
                        metrics["geometry_sha256"] != sha(geometry_path) or
                        metrics["train_count"] != 10000 or
                        not math.isclose(metrics["training_wall_sec"],
                                         timing_rows[seed]["dense_train_sec"],
                                         abs_tol=1e-8)):
                    raise ValueError(f"Revised G configuration differs: {seed}")
                model = LayerwiseGANAR(63, 63, projector, activation="relu",
                                       gamma_init=-1.0, anchor_features=False)
            else:
                if metrics["train_count"] != 3660000 or not metrics["require_full_pool"]:
                    raise ValueError(f"Revised L full-pool coverage differs: {seed}")
                model = GenericAblation(63, 63, np.eye(63), "relu",
                                        mode="capacity", correction_width=1887)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            with torch.no_grad():
                prediction = np.concatenate([
                    model(torch.as_tensor(x[start:start + 256],
                                          dtype=torch.float64)).numpy()
                    for start in range(0, len(x), 256)])
            mse = float(np.mean((prediction - standardized_target) ** 2))
            physical = prediction * raw["z_scale"] + raw["z_mean"]
            residual = statistics.mean(float(np.linalg.norm(
                system.residual(state, q)) / math.sqrt(system.state_dimension))
                for state, q in zip(physical, forcing))
            if (not math.isclose(mse, reference[seed][f"{arm}_mse"],
                                 rel_tol=1e-8, abs_tol=1e-10) or
                    not math.isclose(residual, reference[seed][f"{arm}_residual"],
                                     rel_tol=1e-8, abs_tol=1e-10)):
                raise ValueError(f"Revised fresh-holdout replay differs: {arm}/{seed}")
            pair[f"{arm}_mse"] = mse
            pair[f"{arm}_residual"] = residual
            pair[f"{arm}_train_sec"] = metrics["training_wall_sec"]
            pair[f"{arm}_optimizer_steps"] = metrics["optimizer_steps"]
            pair[f"{arm}_checkpoint_sha256"] = sha(checkpoint)
        pair["mse_gain_pct"] = 100 * (1 - pair["g_mse"] / pair["l_mse"])
        pair["residual_gain_pct"] = 100 * (
            1 - pair["g_residual"] / pair["l_residual"])
        rows.append(pair)
    kuramoto = next(row for row in q3["systems"] if row["system"] == "kuramoto64")
    paired_mse = [row["mse_gain_pct"] for row in rows]
    paired_residual = [row["residual_gain_pct"] for row in rows]
    result = {"status": "PASS_REVISED_KURAMOTO_FRESH_HOLDOUT_SEQUENTIAL_G_L",
              "protocol_id": cfg["protocol_id"], "rows": rows,
              "geometry_centers": cfg["geometry_centers"],
              "extra_label_count": kuramoto["extra_count"],
              "geometry_construction_sec": kuramoto["geometry_construction_sec"],
              "label_generation_sec": kuramoto["label_generation_sec"],
              "geometry_stage_sec": (kuramoto["geometry_construction_sec"] +
                                     statistics.mean(row["g_train_sec"] for row in rows)),
              "label_stage_sec": (kuramoto["label_generation_sec"] +
                                  statistics.mean(row["l_train_sec"] for row in rows)),
              "geometry_mse_mean": statistics.mean(row["g_mse"] for row in rows),
              "label_mse_mean": statistics.mean(row["l_mse"] for row in rows),
              "geometry_residual_mean": statistics.mean(row["g_residual"] for row in rows),
              "label_residual_mean": statistics.mean(row["l_residual"] for row in rows),
              "paired_mse_gain_pct_mean": statistics.mean(paired_mse),
              "paired_mse_gain_pct_sample_sd": statistics.stdev(paired_mse),
              "paired_residual_gain_pct_mean": statistics.mean(paired_residual),
              "paired_residual_gain_pct_sample_sd": statistics.stdev(paired_residual),
              "residual_seed_wins": sum(value > 0 for value in paired_residual),
              "original_q3_residual_gain_pct_mean":
                  original_pair["residual_gain_pct_mean"],
              "test_count": len(forcing),
              "revised_row_authorized": True,
              "holdout_used_for_selection": False,
              "original_result_retained_in_supplement": True,
              "source_sha256": {"config": sha(cfg_path),
                                "holdout": sha(holdout_path),
                                "holdout_audit": sha(holdout_audit_path),
                                "timing": sha(timing_path),
                                "selection": sha(selection_path),
                                "original_q3": sha(q3_path),
                                "original_pair_audit": sha(original_audit_path),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "code": sha(Path(__file__))}}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join([
        "# ABok Q3: revised Kuramoto row and original reference", "",
        "The revised G uses the archived 512-center geometry, gamma -1, and",
        "one times the exact equation residual squared during training.",
        "G is retrained sequentially on one device and replayed with the",
        "original full-extra-label L on a new 5,000-case holdout. The original",
        "unregularized comparison is preserved below for provenance.", "",
        "| Protocol | Test cases | Stage G/L s | MSE G/L | Residual G/L | Paired residual gain % ± SD |",
        "|---|---:|---:|---:|---:|---:|",
        "| Revised physics-loss G | 5000 | "
        f"{result['geometry_stage_sec']:.2f}/{result['label_stage_sec']:.2f} | "
        f"{result['geometry_mse_mean']:.6g}/{result['label_mse_mean']:.6g} | "
        f"{result['geometry_residual_mean']:.6g}/{result['label_residual_mean']:.6g} | "
        f"{result['paired_residual_gain_pct_mean']:.2f}"
        f"±{result['paired_residual_gain_pct_sample_sd']:.2f} |",
        "| Original frozen correction | 1000 | "
        f"{kuramoto['geometry_stage_sec']:.2f}/{kuramoto['label_stage_sec']:.2f} | "
        f"{kuramoto['geometry_mse']:.6g}/{kuramoto['label_mse_mean']:.6g} | "
        f"{kuramoto['geometry_residual']:.6g}/{kuramoto['label_residual_mean']:.6g} | "
        f"{original_pair['residual_gain_pct_mean']:.2f}"
        f"±{original_pair['residual_gain_pct_sample_sd']:.2f} |", "",
        "The revised mean residual gain is small relative to its across-seed SD",
        f"and occurs in {result['residual_seed_wins']}/3 seeds. Its stage time is",
        "higher because the equation-residual training adds physical evaluations.",
        "These protocols and test cohorts must remain explicitly distinguished.",
        ""]))
    result["source_sha256"]["report"] = sha(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "workspace", "out", "report"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.workspace, args.out, args.report)
    print(json.dumps({"status": result["status"],
                      "paired_residual_gain_pct_mean":
                      result["paired_residual_gain_pct_mean"],
                      "residual_seed_wins": result["residual_seed_wins"]}))


if __name__ == "__main__":
    main()
