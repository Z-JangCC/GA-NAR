"""Replay the fixed-weight Kuramoto physics-regularized Q3 sensitivity."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from rebuttal.audit_abok_polish_plan import sha


PROTOCOLS = {"ABOK_Q3_KURAMOTO_PHYSICS_V1": 1.0,
             "ABOK_Q3_KURAMOTO_PHYSICS_V2": 10.0,
             "ABOK_Q3_KURAMOTO_PHYSICS_V3": 100.0}


def run(root: Path, workspace: Path, config_path: Path,
        output: Path, table: Path, report: Path) -> dict:
    root, workspace, config_path, output, table, report = (
        path.resolve() for path in (root, workspace, config_path, output,
                                    table, report))
    config = json.loads(config_path.read_text())
    protocol = config["protocol_id"]
    reference_path = root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/summary.json"
    reference = json.loads(reference_path.read_text())
    if (protocol not in PROTOCOLS or config["train_seeds"] != [0, 1, 2] or
            config["physics_weight"] != PROTOCOLS[protocol] or
            config["test_used_for_selection"] or
            reference["status"] !=
            "PASS_ALL_EXTRA_LABELS_TRAINED_THREE_SYSTEMS_NINE_SEEDS"):
        raise ValueError("Kuramoto fixed physics sensitivity source differs")
    torch.set_num_threads(1)
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    projector = np.asarray(json.loads(geometry_path.read_text())["projector"])
    test = raw["test"].astype(int)
    x = ((raw["q"][test] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    target = ((raw["z"][test] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    reference_rows = {row["seed"]: row for row in reference["records"]
                      if row["system"] == "kuramoto64"}
    system = make_system("kuramoto64")
    rows = []
    for seed in config["train_seeds"]:
        folder = root / "rebuttal_runs" / protocol / "kuramoto64/legacy_n" / str(seed)
        metrics_path = folder / "metrics.json"
        checkpoint = folder / "checkpoint.pt"
        vectors_path = folder / "predictions_test.npz"
        metrics = json.loads(metrics_path.read_text())
        if (metrics["protocol"] != protocol or metrics["system"] != "kuramoto64" or
                metrics["seed"] != seed or metrics["variant"] != "legacy_n" or
                metrics["physics_weight"] != PROTOCOLS[protocol] or
                metrics["extra_label_count"] != 0 or
                metrics["train_count"] != 10000 or
                metrics["dataset_sha256"] != sha(dataset_path) or
                metrics["geometry_sha256"] != sha(geometry_path) or
                metrics["checkpoint_sha256"] != sha(checkpoint) or
                metrics["vectors_sha256"] != sha(vectors_path) or
                metrics["test_used_for_selection"] or
                metrics["epochs_completed"] > config["epoch_cap"]):
            raise ValueError(f"Kuramoto physics run differs: seed {seed}")
        model = LayerwiseGANAR(x.shape[1], target.shape[1], projector,
                               activation="relu", gamma_init=-8.0,
                               anchor_features=False)
        model.anchor_only = True
        model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                         weights_only=False)["state_dict"], strict=True)
        model.double().eval()
        with torch.no_grad():
            prediction = np.concatenate([
                model(torch.as_tensor(x[start:start + 256], dtype=torch.float64)).numpy()
                for start in range(0, len(x), 256)])
        with np.load(vectors_path, allow_pickle=False) as saved:
            if not np.array_equal(saved["test_index"], test) or not np.allclose(
                    prediction, saved["prediction_std"], rtol=0, atol=1e-10):
                raise ValueError(f"Kuramoto physics prediction differs: seed {seed}")
        mse = float(np.mean((prediction - target) ** 2))
        physical = prediction * raw["z_scale"] + raw["z_mean"]
        residual = statistics.mean(float(np.linalg.norm(system.residual(state, q)) /
                                         math.sqrt(system.state_dimension))
                                   for state, q in zip(physical, raw["q"][test]))
        if (not np.isclose(mse, metrics["standardized_test_mse"], rtol=1e-8,
                           atol=1e-12) or
                not np.isclose(residual, metrics["physical_residual_mean"],
                               rtol=1e-8, atol=1e-12)):
            raise ValueError(f"Kuramoto physics metrics differ: seed {seed}")
        label = reference_rows[seed]
        rows.append({"seed": seed, "selected_epoch": metrics["best_epoch"],
                     "epochs_completed": metrics["epochs_completed"],
                     "geometry_mse": mse, "labels_mse": label["mse"],
                     "geometry_residual": residual,
                     "labels_residual": label["residual"],
                     "mse_gain_pct": 100 * (label["mse"] - mse) / label["mse"],
                     "residual_gain_pct": 100 * (label["residual"] - residual) /
                                          label["residual"],
                     "geometry_training_sec": metrics["training_wall_sec"],
                     "checkpoint_sha256": sha(checkpoint)})
    if len(rows) != 3:
        raise ValueError("Kuramoto physics three-seed matrix incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"status": "PASS_KURAMOTO_PHYSICS_THREE_STRICT_CHECKPOINT_REPLAYS",
              "protocol_id": protocol, "rows": rows,
              "geometry_mse_mean": statistics.mean(row["geometry_mse"] for row in rows),
              "geometry_residual_mean": statistics.mean(
                  row["geometry_residual"] for row in rows),
              "paired_mse_gain_pct_mean": statistics.mean(
                  row["mse_gain_pct"] for row in rows),
              "paired_mse_gain_pct_sample_sd": statistics.stdev(
                  row["mse_gain_pct"] for row in rows),
              "paired_residual_gain_pct_mean": statistics.mean(
                  row["residual_gain_pct"] for row in rows),
              "paired_residual_gain_pct_sample_sd": statistics.stdev(
                  row["residual_gain_pct"] for row in rows),
              "geometry_training_sec_mean": statistics.mean(
                  row["geometry_training_sec"] for row in rows),
              "geometry_build_sec": next(row for row in reference["systems"]
                                         if row["system"] == "kuramoto64")[
                                         "geometry_construction_sec"],
              "label_generation_sec": next(row for row in reference["systems"]
                                           if row["system"] == "kuramoto64")[
                                           "label_generation_sec"],
              "test_used_for_selection": False,
              "source_sha256": {"config": sha(config_path),
                                "original_q3": sha(reference_path),
                                "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path),
                                "code": sha(Path(__file__)), "table": sha(table)}}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join([
        "# ABok Q3 Kuramoto Physics-Calibrated Geometry Sensitivity", "",
        "This is a separately labeled protocol. It uses the original 512-center",
        "geometry bank and train/validation/test split, trains the same frozen-PM",
        f"legacy correction with supervised MSE plus {PROTOCOLS[protocol]:g} times squared exact",
        "Kuramoto residual, and selects checkpoints by that combined validation",
        "objective. The original G/L matrix remains unchanged.", "",
        "| Seed | Selected epoch | G MSE | L MSE | G residual | L residual | Residual gain % |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *["| " + " | ".join((str(row["seed"]), str(row["selected_epoch"]),
            f"{row['geometry_mse']:.6g}", f"{row['labels_mse']:.6g}",
            f"{row['geometry_residual']:.6g}",
            f"{row['labels_residual']:.6g}",
            f"{row['residual_gain_pct']:.3f}")) + " |" for row in rows],
        "", f"Mean paired residual gain: {result['paired_residual_gain_pct_mean']:.3f}"
        f"±{result['paired_residual_gain_pct_sample_sd']:.3f} percentage points.",
        "This physical-residual training adds equation evaluations during",
        "optimization; it is not the historical Q3 protocol or the submitted",
        "Full GA-NAR model.", ""]))
    result["source_sha256"]["report"] = sha(report)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.workspace, args.config, args.out,
                 args.table, args.report)
    print(json.dumps({"status": result["status"],
                      "paired_residual_gain_pct_mean":
                      result["paired_residual_gain_pct_mean"]}))


if __name__ == "__main__":
    main()
