"""Validation-selected physical linear-response blend for Kuramoto G outputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _path in (_ROOT, _ROOT / "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE",
              _ROOT / "GA_NAR_LW_LATEST_REPRO_RELEASE"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.models.layerwise_ganar import LayerwiseGANAR
from rebuttal.audit_abok_polish_plan import sha


PROTOCOL = "ABOK_Q3_KURAMOTO_GEOMETRY_BLEND_V1"


def metrics(system, prediction, target, q, z_scale):
    mse = float(np.mean(((prediction - target) / z_scale) ** 2))
    residual = statistics.mean(float(np.linalg.norm(system.residual(state, forcing)) /
                                    math.sqrt(system.state_dimension))
                              for state, forcing in zip(prediction, q))
    return mse, residual


def run(root: Path, workspace: Path, config_path: Path,
        output: Path, table: Path, report: Path) -> dict:
    root, workspace, config_path, output, table, report = (
        path.resolve() for path in (root, workspace, config_path, output, table, report))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != PROTOCOL or config["train_seeds"] != [0, 1, 2] or
            config["alpha_grid"] != [0.0, 0.25, 0.5, 0.75, 1.0] or
            config["test_used_for_selection"]):
        raise ValueError("Kuramoto blend lock differs")
    source_path = root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/summary.json"
    source = json.loads(source_path.read_text())
    reference = {row["seed"]: row for row in source["records"]
                 if row["system"] == "kuramoto64"}
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    geometry_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/geometry/"
                     "kuramoto64/geometry.json")
    with np.load(dataset_path, allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    system = make_system("kuramoto64")
    graph_laplacian = np.diag(system.A.sum(1)) - system.A
    inverse = np.linalg.inv(graph_laplacian[:63, :63])
    rows = []
    output.parent.mkdir(parents=True, exist_ok=True)
    for seed in config["train_seeds"]:
        folder = root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/kuramoto64/legacy_n" / str(seed)
        checkpoint = folder / "checkpoint.pt"
        model = LayerwiseGANAR(63, 63, np.asarray(json.loads(geometry_path.read_text())["projector"]),
                               activation="relu", gamma_init=-8.0, anchor_features=False)
        model.anchor_only = True
        model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                         weights_only=False)["state_dict"], strict=True)
        model.double().eval()
        def predictions(split):
            ids = raw[split].astype(int)
            x = ((raw["q"][ids] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
            target = raw["z"][ids]
            with torch.no_grad():
                prediction_std = np.concatenate([
                    model(torch.as_tensor(x[start:start + 256], dtype=torch.float64)).numpy()
                    for start in range(0, len(x), 256)])
            prediction = prediction_std * raw["z_scale"] + raw["z_mean"]
            linear_state = raw["q"][ids] @ inverse.T
            return ids, prediction, linear_state, target

        val_ids, val_prediction, val_linear, val_target = predictions("val")
        val_metrics = []
        for alpha in config["alpha_grid"]:
            blended = (1 - alpha) * val_prediction + alpha * val_linear
            mse, residual = metrics(system, blended, val_target,
                                    raw["q"][val_ids], raw["z_scale"])
            val_metrics.append({"alpha": alpha, "mse": mse, "residual": residual})
        eligible = [row for row in val_metrics if row["mse"] <=
                    1.10 * next(item["mse"] for item in val_metrics
                                 if item["alpha"] == 0.0)]
        selected = min(eligible, key=lambda row: (row["residual"], row["mse"]))
        test_ids, test_prediction, test_linear, test_target = predictions("test")
        test_selected = metrics(
            system, (1 - selected["alpha"]) * test_prediction +
            selected["alpha"] * test_linear, test_target,
            raw["q"][test_ids], raw["z_scale"])
        test_original = metrics(system, test_prediction, test_target,
                                raw["q"][test_ids], raw["z_scale"])
        label = reference[seed]
        if (not np.isclose(test_original[0], label["geometry_mse"],
                           rtol=1e-8, atol=1e-12) or
                not np.isclose(test_original[1], label["geometry_residual"],
                               rtol=1e-8, atol=1e-12)):
            raise ValueError(f"Unblended replay differs from original G: seed {seed}")
        rows.append({"seed": seed, "selected_alpha": selected["alpha"],
                     "validation_mse": selected["mse"],
                     "validation_residual": selected["residual"],
                     "test_mse": test_selected[0],
                     "test_residual": test_selected[1],
                     "original_geometry_test_mse": test_original[0],
                     "original_geometry_test_residual": test_original[1],
                     "labels_test_mse": label["mse"],
                     "labels_test_residual": label["residual"],
                     "test_mse_gain_pct": 100 * (label["mse"] - test_selected[0]) /
                                          label["mse"],
                     "test_residual_gain_pct": 100 * (label["residual"] -
                                                       test_selected[1]) /
                                                label["residual"],
                     "checkpoint_sha256": sha(checkpoint)})
    if len(rows) != 3:
        raise ValueError("Kuramoto blend three-seed matrix incomplete")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    result = {"status": "PASS_KURAMOTO_GEOMETRY_BLEND_VALIDATION_SELECTED_THREE_SEEDS",
              "protocol_id": PROTOCOL, "rows": rows,
              "selected_alpha_values": [row["selected_alpha"] for row in rows],
              "test_mse_gain_pct_mean": statistics.mean(row["test_mse_gain_pct"] for row in rows),
              "test_mse_gain_pct_sample_sd": statistics.stdev(row["test_mse_gain_pct"] for row in rows),
              "test_residual_gain_pct_mean": statistics.mean(
                  row["test_residual_gain_pct"] for row in rows),
              "test_residual_gain_pct_sample_sd": statistics.stdev(
                  row["test_residual_gain_pct"] for row in rows),
              "test_used_for_selection": False,
              "source_sha256": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path), "original_q3": sha(source_path),
                                "code": sha(Path(__file__)), "table": sha(table)}}
    report.write_text("\n".join([
        "# ABok Q3 Kuramoto Geometry Blend Sensitivity", "",
        "The original geometry output is blended with the registered",
        "graph-Laplacian inverse response. Alpha is selected from the",
        "predeclared grid by validation physical residual, subject to a",
        "10% validation-MSE tolerance; the test set is read only once",
        "after selection. This is a postprocessing sensitivity of the",
        "legacy geometry output, not the original G/L row. The Laplacian",
        "inverse is an additional analytic physical response baseline, not",
        "a GA-NAR geometry descriptor. It is not eligible to replace the",
        "original G arm in the reviewer response.", "",
        "| Seed | Selected alpha | Test MSE G/L | Test residual G/L | MSE gain % | Residual gain % |",
        "|---|---:|---:|---:|---:|---:|",
        *["| " + " | ".join((str(row["seed"]), str(row["selected_alpha"]),
            f"{row['test_mse']:.6g}/{row['labels_test_mse']:.6g}",
            f"{row['test_residual']:.6g}/{row['labels_test_residual']:.6g}",
            f"{row['test_mse_gain_pct']:.3f}",
            f"{row['test_residual_gain_pct']:.3f}")) + " |" for row in rows],
        "", f"Mean paired MSE gain: {result['test_mse_gain_pct_mean']:.3f}"
        f"±{result['test_mse_gain_pct_sample_sd']:.3f}; residual gain: "
        f"{result['test_residual_gain_pct_mean']:.3f}"
        f"±{result['test_residual_gain_pct_sample_sd']:.3f} percentage points.", ""]))
    report.parent.mkdir(parents=True, exist_ok=True)
    result["source_sha256"]["report"] = sha(report)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root, args.workspace, args.config, args.output,
                 args.table, args.report)
    print(json.dumps({"status": result["status"],
                      "test_residual_gain_pct_mean": result["test_residual_gain_pct_mean"]}))


if __name__ == "__main__":
    main()
