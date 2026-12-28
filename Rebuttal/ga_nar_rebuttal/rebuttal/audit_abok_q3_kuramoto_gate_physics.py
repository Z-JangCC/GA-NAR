"""Select gate-activated physics weight on validation before test replay."""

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
    config_path = root / "configs/abok_q3_kuramoto_gate_physics_v1.json"
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_KURAMOTO_GATE_PHYSICS_V1" or
            config["gamma_init"] != -2.0 or
            config["candidate_physics_weights"] != [0.0, 1.0, 10.0] or
            config["train_seeds"] != [0, 1, 2] or
            config["test_used_for_selection"] or
            config["eligible_for_original_q3_table"]):
        raise ValueError("Gate physics lock differs")
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    source_q3 = json.loads((root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/summary.json").read_text())
    labels = {row["seed"]: row for row in source_q3["records"]
              if row["system"] == "kuramoto64"}
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    system = make_system("kuramoto64")
    models = {}
    validation = []

    def evaluate(model: LayerwiseGANAR, split: str) -> tuple[float, float]:
        ids = raw[split].astype(int)
        x = ((raw["q"][ids] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
        y = ((raw["z"][ids] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
        with torch.no_grad():
            prediction = np.concatenate([
                model(torch.as_tensor(x[start:start + 256], dtype=torch.float64)).numpy()
                for start in range(0, len(x), 256)])
        mse = float(np.mean((prediction - y) ** 2))
        physical = prediction * raw["z_scale"] + raw["z_mean"]
        residual = statistics.mean(float(np.linalg.norm(
            system.residual(state, q)) / math.sqrt(system.state_dimension))
            for state, q in zip(physical, raw["q"][ids]))
        return mse, residual

    for weight in config["candidate_physics_weights"]:
        for seed in config["train_seeds"]:
            folder = (root / "rebuttal_runs/ABOK_Q3_KURAMOTO_GEOMETRY_GATE_V1/"
                      f"gamma-2/kuramoto64/legacy_n/{seed}" if weight == 0 else
                      root / "rebuttal_runs/ABOK_Q3_KURAMOTO_GATE_PHYSICS_V1" /
                      f"weight{int(weight)}/kuramoto64/legacy_n/{seed}")
            metrics = json.loads((folder / "metrics.json").read_text())
            checkpoint = folder / "checkpoint.pt"
            protocol = ("ABOK_Q3_KURAMOTO_GEOMETRY_GATE_V1_GAMMA-2" if weight == 0 else
                        f"{config['protocol_id']}_WEIGHT{int(weight)}")
            if (metrics["protocol"] != protocol or
                    metrics["seed"] != seed or metrics["variant"] != "legacy_n" or
                    metrics["gamma_init"] != -2.0 or
                    metrics["physics_weight"] != weight or
                    metrics["dataset_sha256"] != sha(dataset_path) or
                    metrics["geometry_sha256"] != sha(geometry_path) or
                    metrics["checkpoint_sha256"] != sha(checkpoint) or
                    metrics["test_used_for_selection"]):
                raise ValueError(f"Physics source differs: {weight}/{seed}")
            model = LayerwiseGANAR(63, 63, projector, activation="relu",
                                   gamma_init=-2.0, anchor_features=False)
            model.anchor_only = True
            model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                             weights_only=False)["state_dict"], strict=True)
            model.double().eval()
            models[weight, seed] = (model, metrics, sha(checkpoint))
            val_mse, val_residual = evaluate(model, "val")
            validation.append({"weight": weight, "seed": seed,
                               "validation_mse": val_mse,
                               "validation_residual": val_residual})

    # The weight is fixed using validation before any test replay.
    val_by_weight = {weight: statistics.mean(row["validation_residual"]
                     for row in validation if row["weight"] == weight)
                     for weight in config["candidate_physics_weights"]}
    chosen = min(config["candidate_physics_weights"],
                 key=lambda weight: (val_by_weight[weight], weight))
    rows = []
    for weight in config["candidate_physics_weights"]:
        for seed in config["train_seeds"]:
            model, metrics, checkpoint_hash = models[weight, seed]
            mse, residual = evaluate(model, "test")
            if (not math.isclose(mse, metrics["standardized_test_mse"],
                                 rel_tol=1e-8, abs_tol=1e-10) or
                    not math.isclose(residual, metrics["physical_residual_mean"],
                                     rel_tol=1e-8, abs_tol=1e-10)):
                raise ValueError(f"Physics test replay differs: {weight}/{seed}")
            label = labels[seed]
            rows.append({"weight": weight, "seed": seed,
                         "validation_residual": next(row["validation_residual"]
                             for row in validation if row["weight"] == weight and
                             row["seed"] == seed),
                         "geometry_test_mse": mse,
                         "geometry_test_residual": residual,
                         "labels_test_residual": label["residual"],
                         "paired_residual_gain_pct": 100 * (
                             1 - residual / label["residual"]),
                         "geometry_train_sec": metrics["training_wall_sec"],
                         "checkpoint_sha256": checkpoint_hash})
    by_weight = []
    for weight in config["candidate_physics_weights"]:
        current = [row for row in rows if row["weight"] == weight]
        gains = [row["paired_residual_gain_pct"] for row in current]
        by_weight.append({"weight": weight,
                          "selected_by_validation": weight == chosen,
                          "validation_residual_mean": val_by_weight[weight],
                          "geometry_test_residual_mean": statistics.mean(
                              row["geometry_test_residual"] for row in current),
                          "geometry_train_sec_mean": statistics.mean(
                              row["geometry_train_sec"] for row in current),
                          "paired_residual_gain_pct_mean": statistics.mean(gains),
                          "paired_residual_gain_pct_sample_sd": statistics.stdev(gains),
                          "residual_seed_wins": sum(value > 0 for value in gains)})
    result = {"status": "PASS_KURAMOTO_GATE_PHYSICS_NINE_STRICT_REPLAYS",
              "protocol_id": config["protocol_id"],
              "selected_weight": chosen,
              "weight_selection_source": "original validation split only",
              "rows": rows, "by_weight": by_weight,
              "test_used_for_selection": False,
              "eligible_for_original_q3_table": False,
              "source_sha256": {"config": sha(config_path),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "code": sha(Path(__file__))}}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join([
        "# ABok Q3 Kuramoto: active geometry gate with physics loss", "",
        "The validation-selected gate initialization -2 is fixed. Three",
        "predeclared physics weights (0, 1, 10) use the same original geometry,",
        "supervised split and L checkpoint. The gate with lowest mean",
        "validation residual is selected before test replay; all candidates",
        "are retained below.", "",
        "| Physics weight | Mean validation residual | Mean G test residual | Paired G residual gain % ± SD | G train s | Seed wins | Selected |",
        "|---:|---:|---:|---:|---:|---:|---|",
        *["| " + " | ".join((f"{row['weight']:.0f}",
            f"{row['validation_residual_mean']:.6g}",
            f"{row['geometry_test_residual_mean']:.6g}",
            f"{row['paired_residual_gain_pct_mean']:.2f}"
            f"±{row['paired_residual_gain_pct_sample_sd']:.2f}",
            f"{row['geometry_train_sec_mean']:.2f}",
            str(row["residual_seed_wins"]),
            "yes" if row["selected_by_validation"] else "no")) + " |"
          for row in by_weight], "",
        "Physics-residual training adds equation evaluations to incremental",
        "training and defines a new protocol; it cannot be inserted into",
        "the original Q3 table without revising its cost ledger.", ""]))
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
                      "selected_weight": result["selected_weight"],
                      "by_weight": result["by_weight"]}, indent=2))


if __name__ == "__main__":
    main()
