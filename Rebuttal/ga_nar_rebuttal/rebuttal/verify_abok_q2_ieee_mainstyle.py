"""Strictly replay IEEE main-style resampling on original model outputs."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.run_one import build_model
from rebuttal.verify_abok_q2_heat_mainstyle import prediction, residual_mean, sha


EXPERIMENT = "ABOK_Q2_IEEE_MAINSTYLE_V1"
SYSTEM = "ieee118_acpf"


def verify(workspace: Path, config_path: Path, runs: Path, audit: Path,
           table: Path) -> dict:
    torch.set_num_threads(1)
    workspace, config_path, runs, audit, table = (path.resolve() for path in
                                                  (workspace, config_path, runs, audit, table))
    config = json.loads(config_path.read_text())
    summary_path = runs / EXPERIMENT / "summary.json"
    summary = json.loads(summary_path.read_text())
    expected = {(bank, seed) for bank in config["bank_seeds"]
                for seed in config["train_seeds"]}
    if (summary["status"] != "EXPLORATORY_COMPLETE" or summary["jobs"] != 9 or
            summary["failures"] or summary["config_sha256"] != sha(config_path) or
            {(row["bank_seed"], row["train_seed"]) for row in summary["results"]} != expected or
            summary["test_used_for_selection"] or summary["paper_faithful_result"]):
        raise ValueError("Incomplete IEEE main-style nine-run matrix")
    release = workspace / config["source_release"]
    data = load_independent_dataset(SYSTEM, release)
    original_path = release / "data_store/processed" / SYSTEM / "dataset.npz"
    v2_path = workspace / config["geometry_dataset"]
    if data.manifest["dataset_sha256"] != sha(original_path):
        raise ValueError("Original IEEE model dataset changed")
    with np.load(original_path, allow_pickle=False) as raw, np.load(v2_path, allow_pickle=False) as v2:
        for key in ("q", "q_mean", "q_scale", "train", "val", "test"):
            if not np.array_equal(raw[key], v2[key]):
                raise ValueError(f"IEEE v2 geometry differs in {key}")
        if raw["z"].shape[1] != 181 or v2["z"].shape[1] != 180:
            raise ValueError("IEEE original/v2 output contract changed")
        q_test = raw["q"][data.test]
        z_mean, z_scale = raw["z_mean"], raw["z_scale"]
    x_test, y_test = data.x[data.test], data.y[data.test]
    physics = make_system(SYSTEM)
    baseline = {}
    for seed in config["train_seeds"]:
        folder = release / "ganar_lw_independent/results" / SYSTEM / "pm_relu" / str(seed)
        checkpoint = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)
        model = build_model("pm_relu", data)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        predicted = prediction(model, x_test)
        mse = float(np.mean((predicted - y_test) ** 2))
        saved = json.loads((folder / "metrics.json").read_text())
        if not np.isclose(mse, saved["mse_std"], atol=1e-12, rtol=1e-8):
            raise ValueError(f"IEEE baseline replay differs: {seed}")
        baseline[seed] = (mse, residual_mean(physics, predicted * z_scale + z_mean, q_test))

    rows = []
    for bank, seed in sorted(expected):
        target = runs / "ABOK_Q2_IEEE_MAINSTYLE_TARGETS_V1" / SYSTEM / str(bank) / "targets.npz"
        target_hash = sha(target)
        if summary["target_bank_sha256"][str(bank)] != target_hash:
            raise ValueError(f"IEEE target bank changed: {bank}")
        manifest_path = target.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        if (manifest["source_sha256"]["model_dataset"] != sha(original_path) or
                manifest["source_sha256"]["geometry_dataset"] != sha(v2_path) or
                manifest["source_sha256"]["targets"] != target_hash or
                manifest["geometry_output_dimension"] != 180 or
                manifest["model_output_dimension"] != 181 or
                not manifest["train_only"] or manifest["test_used"]):
            raise ValueError(f"IEEE target provenance differs: {bank}")
        with np.load(target, allow_pickle=False) as arrays:
            projector = arrays["projector"]
        model_data = dataclasses.replace(data, projector=projector)
        model = build_model("ganar_relu", model_data,
                            gamma_init=-8.0, anchor_features=False)
        model.anchor_only = True
        folder = runs / EXPERIMENT / str(bank) / str(seed) / "results" / SYSTEM / "ganar_relu" / str(seed)
        checkpoint_path, metrics_path = folder / "checkpoint.pt", folder / "metrics.json"
        metrics = json.loads(metrics_path.read_text())
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(state, strict=True)
        predicted = prediction(model, x_test)
        mse = float(np.mean((predicted - y_test) ** 2))
        if (not np.isclose(mse, metrics["mse_std"], atol=1e-12, rtol=1e-8) or
                metrics["data_manifest"].get("abok_target_sha256") != target_hash or
                metrics["data_manifest"].get("abok_bank_seed") != bank or
                metrics["data_manifest"].get("abok_geometry_dataset_sha256") != sha(v2_path) or
                not metrics["ridge_adapter"]):
            raise ValueError(f"IEEE checkpoint replay differs: {bank}/{seed}")
        residual = residual_mean(physics, predicted * z_scale + z_mean, q_test)
        base_mse, base_residual = baseline[seed]
        rows.append({"bank_seed": bank, "train_seed": seed,
                     "rank": int(round(float(np.trace(projector)))),
                     "mse_std": mse, "baseline_mse_std": base_mse,
                     "mse_gain_pct": 100 * (1 - mse / base_mse),
                     "physical_residual_mean": residual,
                     "baseline_physical_residual_mean": base_residual,
                     "residual_gain_pct": 100 * (1 - residual / base_residual),
                     "best_epoch": metrics["best_epoch"],
                     "rho_head_weight_norm": float(torch.linalg.vector_norm(state["rho_head.weight"])),
                     "pi_head_weight_norm": float(torch.linalg.vector_norm(state["pi_head.weight"])),
                     "checkpoint_sha256": sha(checkpoint_path),
                     "metrics_sha256": sha(metrics_path),
                     "target_sha256": target_hash})
    by_bank = []
    for bank in config["bank_seeds"]:
        members = [row for row in rows if row["bank_seed"] == bank]
        by_bank.append({"bank_seed": bank, "rank": members[0]["rank"],
                        "n_train_seeds": len(members),
                        "mse_mean": statistics.mean(row["mse_std"] for row in members),
                        "residual_mean": statistics.mean(row["physical_residual_mean"] for row in members),
                        "mse_gain_mean_pct": statistics.mean(row["mse_gain_pct"] for row in members),
                        "residual_gain_mean_pct": statistics.mean(row["residual_gain_pct"] for row in members)})
    bank_mse = [row["mse_mean"] for row in by_bank]
    bank_residual = [row["residual_mean"] for row in by_bank]
    result = {"status": "PASS_NINE_IEEE_MAINSTYLE_CHECKPOINT_REPLAYS_EXPLORATORY",
              "jobs": len(rows), "independent_banks": len(by_bank),
              "supervised_splits_fixed": True, "rho_pi_weights": [.5, .5],
              "geometry_output_dimension": 180, "model_output_dimension": 181,
              "test_used_for_selection": False, "paper_faithful_result": False,
              "all_mse_gains_positive": all(row["mse_gain_pct"] > 0 for row in rows),
              "all_residual_gains_positive": all(row["residual_gain_pct"] > 0 for row in rows),
              "mse_bank_mean_range_pct": 100 * (max(bank_mse) - min(bank_mse)) / statistics.mean(bank_mse),
              "residual_bank_mean_range_pct": 100 * (max(bank_residual) - min(bank_residual)) / statistics.mean(bank_residual),
              "rows": rows, "by_bank": by_bank,
              "source_sha256": {"config": sha(config_path), "launcher_summary": sha(summary_path),
                                "model_dataset": sha(original_path),
                                "geometry_dataset": sha(v2_path),
                                "code": sha(Path(__file__))},
              "claim_boundary": "Table-3-style rho/pi-supervised legacy anchor-only IEEE path using compatible 180-output v2 geometry response and original 181-output model. Appendix J and layerwise mechanism are not certified."}
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    result["source_sha256"]["table"] = sha(table)
    audit.parent.mkdir(parents=True, exist_ok=True)
    audit.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace, args.config, args.runs, args.audit, args.table)
    print(json.dumps({key: result[key] for key in
                      ("status", "all_mse_gains_positive", "all_residual_gains_positive",
                       "mse_bank_mean_range_pct", "residual_bank_mean_range_pct", "by_bank")}, indent=2))


if __name__ == "__main__":
    main()
