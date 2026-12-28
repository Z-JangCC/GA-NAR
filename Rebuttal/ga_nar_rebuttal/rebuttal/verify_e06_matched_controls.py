"""Verify capacity-matched E06 controls against paired legacy H7 runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system


SETTINGS = (("ieee118_acpf", "relu"), ("kuramoto64", "relu"),
            ("nonlinear_heat_fem", "softplus"))
MODES = ("capacity", "generic")
SEEDS = (0, 1, 2)
STATUS = "E06_18_MATCHED_CONTROLS_MSE_AND_RESIDUAL_VERIFIED"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    workspace = root.parents[1]
    source = workspace / "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE"
    run_root = root / "rebuttal_runs/E06_MATCHED_CONTROLS_V1"
    launcher_path = run_root / "summary.json"
    launcher = json.loads(launcher_path.read_text())
    if (launcher["status"] != "E06_18_CAPACITY_MATCHED_CONTROLS_EXPLORATORY_COMPLETE" or
            launcher["jobs"] != 18 or launcher["failed"] or
            launcher["paper_faithful_result"] or launcher["test_used_for_selection"]):
        raise ValueError("E06 capacity-matched launch is incomplete")
    launch_lookup = {(row["system"], row["mode"], int(row["seed"])): row
                     for row in launcher["rows"]}
    legacy_path = root / "audits/e06_mse_residual_verification.json"
    legacy = json.loads(legacy_path.read_text())
    full_lookup = {(row["system"], row["seed"]): row for row in legacy["rows"]
                   if row["cohort"] == "h7_representative_paired_warm" and
                   row["method"].startswith("ganar_")}
    rows, pairs = [], []
    for system, activation in SETTINGS:
        dataset_path = source / "data_store/processed" / system / "dataset.npz"
        with np.load(dataset_path, allow_pickle=False) as dataset:
            test = dataset["test"].astype(int)
            q_test = dataset["q"][test]
            target_std = (dataset["z"][test] - dataset["z_mean"]) / dataset["z_scale"]
        physical_system = make_system(system)
        for mode in MODES:
            method = f"{mode}_matched_{activation}"
            for seed in SEEDS:
                run_dir = run_root / system / method / str(seed)
                metrics_path, checkpoint_path, vectors_path = (run_dir / name for name in
                                                                ("metrics.json", "checkpoint.pt", "predictions_test.npz"))
                metrics = json.loads(metrics_path.read_text())
                if (metrics["status"] != "E06_CAPACITY_MATCHED_CONTROL_EXPLORATORY_NOT_PAPER_FAITHFUL" or
                        metrics["system"] != system or metrics["activation"] != activation or
                        metrics["mode"] != mode or int(metrics["seed"]) != seed or
                        metrics["paper_faithful_result"] or metrics["test_used_for_selection"] or
                        metrics["dataset_sha256"] != sha(dataset_path) or
                        metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                        metrics["vectors_sha256"] != sha(vectors_path) or
                        not metrics["warm_anchor_exact"] or
                        metrics["relative_parameter_gap"] > 0.001 or
                        metrics["active_parameters_last_step"] != metrics["trainable_parameters"]):
                    raise ValueError(f"invalid E06 matched control: {run_dir}")
                warm_path = source / "ganar_lw_independent/results" / system / f"pm_{activation}" / str(seed) / "checkpoint.pt"
                warm = torch.load(warm_path, map_location="cpu", weights_only=False)["state_dict"]
                saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
                if (metrics["warm_checkpoint_sha256"] != sha(warm_path) or
                        not all(torch.equal(saved["anchor." + key],
                                            value.to(saved["anchor." + key].dtype))
                                for key, value in warm.items())):
                    raise ValueError(f"paired PM anchor changed: {run_dir}")
                with np.load(vectors_path, allow_pickle=False) as vectors:
                    if not np.array_equal(vectors["test_index"], test):
                        raise ValueError(f"E06 test IDs changed: {run_dir}")
                    prediction_std, physical_pred = vectors["prediction_std"], vectors["physical_prediction"]
                    residuals = vectors["residual_per_sample"]
                mse = float(np.mean((prediction_std - target_std) ** 2))
                residual = float(np.mean(residuals))
                if (abs(mse - metrics["mse_std"]) > 1e-10 or
                        abs(residual - metrics["residual_mean"]) > 1e-12 or
                        not np.isfinite(residuals).all()):
                    raise ValueError(f"E06 saved MSE/residual vector differs: {run_dir}")
                for index in (0, len(test) - 1):
                    checked = (np.linalg.norm(physical_system.residual(physical_pred[index], q_test[index])) /
                               math.sqrt(physical_system.state_dimension))
                    if abs(checked - residuals[index]) > 1e-10:
                        raise ValueError(f"E06 physical residual spot check differs: {run_dir}")
                launch = launch_lookup[(system, mode, seed)]
                if (launch["metrics_sha256"] != sha(metrics_path) or
                        launch["checkpoint_sha256"] != sha(checkpoint_path) or
                        launch["vectors_sha256"] != sha(vectors_path)):
                    raise ValueError(f"E06 launcher artifact binding differs: {run_dir}")
                full = full_lookup[(system, seed)]
                rows.append({"system": system, "activation": activation, "mode": mode,
                             "method": method, "seed": seed,
                             "mse_std": mse, "residual_mean": residual,
                             "residual_sample_sd": float(np.std(residuals, ddof=1)),
                             "trainable_parameters": metrics["trainable_parameters"],
                             "active_parameters_last_step": metrics["active_parameters_last_step"],
                             "reference_trainable_parameters": metrics["reference_trainable_parameters"],
                             "relative_parameter_gap": metrics["relative_parameter_gap"],
                             "physical_geometry_features": metrics["physical_geometry_features"],
                             "training_wall_sec": metrics["training_wall_sec"],
                             "warm_checkpoint_sha256": sha(warm_path),
                             "checkpoint_sha256": sha(checkpoint_path),
                             "vectors_sha256": sha(vectors_path),
                             "metrics_sha256": sha(metrics_path)})
                pairs.append({"system": system, "activation": activation,
                              "mode": mode, "seed": seed,
                              "control_minus_legacy_ganar_mse": mse - full["mse_std"],
                              "control_minus_legacy_ganar_residual": residual - full["residual_mean"]})
    summaries = []
    for system, activation in SETTINGS:
        for mode in MODES:
            group = [row for row in rows if row["system"] == system and row["mode"] == mode]
            summaries.append({"system": system, "activation": activation, "mode": mode,
                              "method": f"{mode}_matched_{activation}",
                              "seed_count": len(group),
                              "mse_mean": statistics.mean(row["mse_std"] for row in group),
                              "mse_sample_sd": statistics.stdev(row["mse_std"] for row in group),
                              "residual_mean": statistics.mean(row["residual_mean"] for row in group),
                              "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in group),
                              "trainable_parameters": group[0]["trainable_parameters"],
                              "reference_trainable_parameters": group[0]["reference_trainable_parameters"],
                              "relative_parameter_gap": group[0]["relative_parameter_gap"]})
    report = {"status": STATUS, "jobs": len(rows),
              "settings": [{"system": system, "activation": activation} for system, activation in SETTINGS],
              "modes": list(MODES), "seeds": list(SEEDS),
              "max_relative_parameter_gap": max(row["relative_parameter_gap"] for row in rows),
              "all_trainable_parameters_active_on_last_step": all(
                  row["active_parameters_last_step"] == row["trainable_parameters"] for row in rows),
              "paired_anchor_verified": True,
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "rows": rows, "summaries": summaries, "paired_differences": pairs,
              "source_hashes": {"launcher": sha(launcher_path),
                                "legacy_dual_metric": sha(legacy_path),
                                "code": sha(Path(__file__))},
              "scope": "Two capacity-matched H7 control classes with exact paired anchors, same split/seed/epoch budget, all-sample MSE and physical residual vectors. Capacity mode has no physical geometry features; Generic mode uses the train geometry bank. The compared GANR remains the legacy anchor-only path, not Eq. (9)-(14)."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.out)
    print(json.dumps({"status": report["status"], "jobs": report["jobs"],
                      "max_relative_parameter_gap": report["max_relative_parameter_gap"],
                      "summaries": report["summaries"]}, indent=2))


if __name__ == "__main__":
    main()
