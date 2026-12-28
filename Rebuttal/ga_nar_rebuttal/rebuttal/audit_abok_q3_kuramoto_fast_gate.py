"""Select fast Kuramoto geometry training by validation and stage-time cap."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from rebuttal.run_abok_q3_kuramoto_symmetric_calibration import sha


def run(root: Path, workspace: Path, output: Path, report: Path) -> dict:
    root, workspace, output, report = (p.resolve() for p in
                                       (root, workspace, output, report))
    torch.set_num_threads(1)
    cfg_path = root / "configs/abok_q3_kuramoto_fast_gate_v1.json"
    cfg = json.loads(cfg_path.read_text())
    if (cfg["protocol_id"] != "ABOK_Q3_KURAMOTO_FAST_GATE_V1" or
            cfg["gamma_init"] != -1.0 or cfg["physics_weight"] != 1.0 or
            cfg["candidate_learning_rates"] != [0.002, 0.003] or
            cfg["epoch_cap"] != 100 or cfg["train_seeds"] != [0, 1, 2] or
            cfg["test_used_for_selection"] or
            cfg["eligible_for_original_q3_table"]):
        raise ValueError("Fast gate lock differs")
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    system = make_system("kuramoto64")
    q3 = json.loads((root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/summary.json").read_text())
    labels = {row["seed"]: row for row in q3["records"]
              if row["system"] == "kuramoto64"}
    models = {}
    validation = []

    def evaluate(model: LayerwiseGANAR, split: str) -> tuple[float, float]:
        ids = raw[split].astype(int)
        x = ((raw["q"][ids] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
        y = ((raw["z"][ids] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
        with torch.no_grad():
            pred = np.concatenate([
                model(torch.as_tensor(x[start:start + 256], dtype=torch.float64)).numpy()
                for start in range(0, len(x), 256)])
        mse = float(np.mean((pred - y) ** 2))
        physical = pred * raw["z_scale"] + raw["z_mean"]
        residual = statistics.mean(float(np.linalg.norm(
            system.residual(state, q)) / math.sqrt(system.state_dimension))
            for state, q in zip(physical, raw["q"][ids]))
        return mse, residual

    for lr in cfg["candidate_learning_rates"]:
        for seed in cfg["train_seeds"]:
            folder = (root / "rebuttal_runs/ABOK_Q3_KURAMOTO_FAST_GATE_V1" /
                      f"lr{lr}/kuramoto64/legacy_n/{seed}")
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            if (metrics["protocol"] != f"{cfg['protocol_id']}_LR{lr}" or
                    metrics["seed"] != seed or metrics["variant"] != "legacy_n" or
                    metrics["gamma_init"] != -1.0 or
                    metrics["physics_weight"] != 1.0 or
                    metrics["learning_rate"] != lr or
                    metrics["epochs_completed"] > cfg["epoch_cap"] or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["geometry_sha256"] != sha(geometry_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_used_for_selection"]):
                raise ValueError(f"Fast candidate source differs: {lr}/{seed}")
            model = LayerwiseGANAR(63, 63, projector, activation="relu",
                                   gamma_init=-1.0, anchor_features=False)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            models[lr, seed] = (model, metrics, sha(checkpoint))
            mse, residual = evaluate(model, "val")
            validation.append({"lr": lr, "seed": seed,
                               "mse": mse, "residual": residual,
                               "train_sec": metrics["training_wall_sec"]})

    val_by_lr = {lr: statistics.mean(row["residual"] for row in validation
                 if row["lr"] == lr) for lr in cfg["candidate_learning_rates"]}
    train_by_lr = {lr: statistics.mean(row["train_sec"] for row in validation
                   if row["lr"] == lr) for lr in cfg["candidate_learning_rates"]}
    eligible = [lr for lr in cfg["candidate_learning_rates"] if
                train_by_lr[lr] <= cfg["max_geometry_incremental_train_sec"]]
    selected = min(eligible, key=lambda lr: (val_by_lr[lr], lr)) if eligible else None
    rows = []
    for lr in cfg["candidate_learning_rates"]:
        for seed in cfg["train_seeds"]:
            model, metrics, checkpoint_hash = models[lr, seed]
            mse, residual = evaluate(model, "test")
            if (not math.isclose(mse, metrics["standardized_test_mse"],
                                 rel_tol=1e-8, abs_tol=1e-10) or
                    not math.isclose(residual, metrics["physical_residual_mean"],
                                     rel_tol=1e-8, abs_tol=1e-10)):
                raise ValueError(f"Fast candidate test differs: {lr}/{seed}")
            rows.append({"lr": lr, "seed": seed,
                         "validation_residual": next(row["residual"] for row in
                             validation if row["lr"] == lr and row["seed"] == seed),
                         "geometry_test_mse": mse,
                         "geometry_test_residual": residual,
                         "labels_test_residual": labels[seed]["residual"],
                         "paired_residual_gain_pct": 100 * (
                             1 - residual / labels[seed]["residual"]),
                         "geometry_train_sec": metrics["training_wall_sec"],
                         "checkpoint_sha256": checkpoint_hash})
    by_lr = []
    for lr in cfg["candidate_learning_rates"]:
        current = [row for row in rows if row["lr"] == lr]
        gains = [row["paired_residual_gain_pct"] for row in current]
        by_lr.append({"lr": lr, "selected": lr == selected,
                      "within_time_cap": lr in eligible,
                      "validation_residual_mean": val_by_lr[lr],
                      "geometry_test_residual_mean": statistics.mean(
                          row["geometry_test_residual"] for row in current),
                      "geometry_train_sec_mean": train_by_lr[lr],
                      "geometry_stage_sec_mean": cfg["geometry_construction_sec"] +
                          train_by_lr[lr],
                      "paired_residual_gain_pct_mean": statistics.mean(gains),
                      "paired_residual_gain_pct_sample_sd": statistics.stdev(gains),
                      "seed_wins": sum(gain > 0 for gain in gains)})
    result = {"status": "PASS_KURAMOTO_FAST_GATE_SIX_STRICT_REPLAYS",
              "protocol_id": cfg["protocol_id"],
              "selected_lr": selected,
              "selection_source": "validation residual subject to mean training-time cap",
              "rows": rows, "by_lr": by_lr,
              "test_used_for_selection": False,
              "eligible_for_original_q3_table": False,
              "source_sha256": {"config": sha(cfg_path),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "code": sha(Path(__file__))}}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join([
        "# ABok Q3 Kuramoto: cost-constrained fast geometry training", "",
        "Gamma -1 and physics weight 1 are fixed from validation development.",
        "Learning rates 0.002/0.003 have a 100-epoch cap. Candidates are eligible",
        "only when mean incremental training is at most 30.55 seconds, keeping",
        "the geometry construction plus training no slower than original L.",
        "Among eligible candidates, validation residual selects the rate before",
        "all test results are replayed.", "",
        "| LR | G validation residual | G test residual | Paired G residual gain % ± SD | G stage s | Eligible | Selected |",
        "|---:|---:|---:|---:|---:|---|---|",
        *["| " + " | ".join((f"{row['lr']:.3f}",
            f"{row['validation_residual_mean']:.6g}",
            f"{row['geometry_test_residual_mean']:.6g}",
            f"{row['paired_residual_gain_pct_mean']:.2f}"
            f"±{row['paired_residual_gain_pct_sample_sd']:.2f}",
            f"{row['geometry_stage_sec_mean']:.2f}",
            "yes" if row["within_time_cap"] else "no",
            "yes" if row["selected"] else "no")) + " |"
          for row in by_lr], "",
        "The original test split is development-exposed; a newly generated",
        "independent holdout is required before any revised performance claim.",
        "This new physics-loss training protocol also requires its own",
        "physical-operation and full-stage cost accounting.", ""]))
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
                      "selected_lr": result["selected_lr"],
                      "by_lr": result["by_lr"]}, indent=2))


if __name__ == "__main__":
    main()
