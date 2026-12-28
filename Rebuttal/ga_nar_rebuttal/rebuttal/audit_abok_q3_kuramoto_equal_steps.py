"""Replay full-pool Kuramoto label checkpoints under the equal-step sensitivity."""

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
from rebuttal.run_abok_q3_kuramoto_symmetric_calibration import sha


def run(root: Path, workspace: Path, output: Path, report: Path) -> dict:
    root, workspace, output, report = (path.resolve() for path in
                                       (root, workspace, output, report))
    torch.set_num_threads(1)
    config_path = root / "configs/abok_q3_kuramoto_equal_steps_v1.json"
    config = json.loads(config_path.read_text())
    source_path = root / "rebuttal_runs/ABOK_Q3_THREE_SYSTEM_ALL_LABELS_V2/summary.json"
    source = json.loads(source_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_KURAMOTO_EQUAL_STEPS_V1" or
            config["seeds"] != [0, 1, 2] or
            config["label_batch_size"] != 1280 or
            config["expected_label_optimizer_steps"] != 2860 or
            config["test_used_for_selection"] or
            config["eligible_for_original_q3_table"] or
            source["status"] !=
            "PASS_ALL_EXTRA_LABELS_TRAINED_THREE_SYSTEMS_NINE_SEEDS"):
        raise ValueError("Equal-step source lock differs")
    source_rows = {row["seed"]: row for row in source["records"]
                   if row["system"] == "kuramoto64"}
    dataset_path = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed/"
                    "kuramoto64/dataset.npz")
    labels_path = root / config["source_extra_labels"]
    with np.load(dataset_path, allow_pickle=False) as saved:
        raw = {key: saved[key] for key in saved.files}
    test = raw["test"].astype(int)
    x = ((raw["q"][test] - raw["q_mean"]) / raw["q_scale"]).astype(np.float32)
    y = ((raw["z"][test] - raw["z_mean"]) / raw["z_scale"]).astype(np.float32)
    system = make_system("kuramoto64")
    rows = []
    for seed in config["seeds"]:
        folder = (root / "rebuttal_runs/ABOK_Q3_KURAMOTO_EQUAL_STEPS_V1/"
                  "kuramoto64/capacity_warm_nplus" / str(seed))
        metrics = json.loads((folder / "metrics.json").read_text())
        checkpoint = folder / "checkpoint.pt"
        vectors = folder / "predictions_test.npz"
        if (metrics["protocol"] != config["protocol_id"] or
                metrics["seed"] != seed or
                metrics["variant"] != config["label_variant"] or
                metrics["batch_size"] != config["label_batch_size"] or
                metrics["train_count"] != config["label_training_pool_size"] or
                metrics["supervised_examples_seen"] !=
                config["label_training_pool_size"] or
                metrics["optimizer_steps"] !=
                config["expected_label_optimizer_steps"] or
                metrics["epochs_completed"] != config["label_full_pool_epochs"] or
                not metrics["require_full_pool"] or
                metrics["test_used_for_selection"] or
                metrics["dataset_sha256"] != sha(dataset_path) or
                metrics["extra_labels_sha256"] != sha(labels_path) or
                metrics["checkpoint_sha256"] != sha(checkpoint) or
                metrics["vectors_sha256"] != sha(vectors)):
            raise ValueError(f"Equal-step metadata differs: {seed}")
        model = GenericAblation(63, 63, np.eye(63), "relu",
                                mode="capacity", correction_width=1887)
        model.anchor_only = True
        model.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                         weights_only=False)["state_dict"], strict=True)
        model.double().eval()
        with torch.no_grad():
            prediction = np.concatenate([
                model(torch.as_tensor(x[start:start + 256], dtype=torch.float64)).numpy()
                for start in range(0, len(x), 256)])
        with np.load(vectors, allow_pickle=False) as saved:
            if (not np.array_equal(saved["test_index"], test) or
                    not np.allclose(prediction, saved["prediction_std"],
                                    rtol=0, atol=1e-10)):
                raise ValueError(f"Equal-step vectors differ: {seed}")
        mse = float(np.mean((prediction - y) ** 2))
        physical = prediction * raw["z_scale"] + raw["z_mean"]
        residual = statistics.mean(float(np.linalg.norm(
            system.residual(state, q)) / math.sqrt(system.state_dimension))
            for state, q in zip(physical, raw["q"][test]))
        if (not math.isclose(mse, metrics["standardized_test_mse"], rel_tol=1e-8,
                             abs_tol=1e-10) or
                not math.isclose(residual, metrics["physical_residual_mean"],
                                 rel_tol=1e-8, abs_tol=1e-10)):
            raise ValueError(f"Equal-step replay differs: {seed}")
        geometry = source_rows[seed]
        rows.append({"seed": seed,
                     "geometry_optimizer_steps": geometry["geometry_optimizer_steps"],
                     "labels_optimizer_steps": metrics["optimizer_steps"],
                     "labels_training_sec": metrics["training_wall_sec"],
                     "geometry_mse": geometry["geometry_mse"],
                     "labels_mse": mse,
                     "geometry_residual": geometry["geometry_residual"],
                     "labels_residual": residual,
                     "paired_residual_gain_pct": 100 * (
                         1 - geometry["geometry_residual"] / residual),
                     "labels_checkpoint_sha256": sha(checkpoint)})
    gains = [row["paired_residual_gain_pct"] for row in rows]
    result = {"status": "PASS_KURAMOTO_EQUAL_STEPS_THREE_LABEL_CHECKPOINT_REPLAYS",
              "protocol_id": config["protocol_id"], "rows": rows,
              "paired_residual_gain_pct_mean": statistics.mean(gains),
              "paired_residual_gain_pct_sample_sd": statistics.stdev(gains),
              "eligible_for_original_q3_table": False,
              "test_used_for_selection": False,
              "source_sha256": {"config": sha(config_path),
                                "original_q3": sha(source_path),
                                "dataset": sha(dataset_path),
                                "labels": sha(labels_path),
                                "code": sha(Path(__file__))}}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join([
        "# ABok Q3 Kuramoto: all labels with near-matched optimizer steps", "",
        "L traverses the original 10,000 plus 3,650,000 extra physical labels",
        "once, using a fixed batch of 1,280 for 2,860 steps. The original G",
        "checkpoints and generation clocks remain unchanged. This isolates a",
        "training-step sensitivity and is not the original Q3 protocol.", "",
        "| Seed | Steps G/L | Residual G | Residual L | Paired G gain % |",
        "|---|---:|---:|---:|---:|",
        *["| " + " | ".join((str(row["seed"]),
            f"{row['geometry_optimizer_steps']}/{row['labels_optimizer_steps']}",
            f"{row['geometry_residual']:.6g}",
            f"{row['labels_residual']:.6g}",
            f"{row['paired_residual_gain_pct']:.3f}")) + " |" for row in rows],
        "", f"Paired residual gain: {statistics.mean(gains):.2f}"
        f"±{statistics.stdev(gains):.2f}%.",
        "The label arm remains lower in residual for all three seeds.",
        "Batch size differs from the original L arm, so these checkpoints",
        "cannot replace the original Q3 table without an explicitly new protocol.",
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
                      result["paired_residual_gain_pct_mean"]}))


if __name__ == "__main__":
    main()
