"""Replay and aggregate the legacy-path E04-R stability matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import math
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.run_one import build_model


EXPERIMENT = "ABOK_E04R_LEGACY_PATH_V1"
STATUS = "EXPLORATORY_LEGACY_ANCHOR_PATH_NOT_PAPER_FAITHFUL"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(workspace: Path, config_path: Path, runs: Path,
           output: Path, table: Path) -> dict:
    workspace, config_path, runs, output, table = (path.resolve() for path in
                                                   (workspace, config_path, runs,
                                                    output, table))
    config = json.loads(config_path.read_text())
    summary_path = runs / EXPERIMENT / "summary.json"
    summary = json.loads(summary_path.read_text())
    expected = {(system, bank, seed) for system in config["systems"]
                for bank in config["bank_seeds"] for seed in config["train_seeds"]}
    actual = {(r["system"], r["bank_seed"], r["train_seed"])
              for r in summary["results"]}
    if (summary["status"] != STATUS or summary["jobs"] != 27 or
            summary["completed"] != 27 or summary["failures"] or
            summary["test_used_for_selection"] or
            summary["paper_faithful_result"] or actual != expected):
        raise ValueError("legacy-path E04-R matrix is incomplete")
    rows = []
    dataset_cache = {}
    raw_cache = {}
    for system, bank, seed in sorted(expected):
        model_name = f"ganar_{config['activation'][system]}"
        run_dir = runs / EXPERIMENT / system / str(bank) / str(seed)
        metrics_path = run_dir / "results" / system / model_name / str(seed) / "metrics.json"
        checkpoint_path = run_dir / "results" / system / model_name / str(seed) / "checkpoint.pt"
        projector_path = run_dir / "projector.npy"
        metrics = json.loads(metrics_path.read_text())
        if (metrics["model"] != model_name or metrics["system"] != system or
                metrics["seed"] != seed or metrics["protocol_hash"] !=
                "ba5190a4490ba542db31e67bec5553cc181209bbe4e4e577d780b554632706e1" or
                metrics["ridge_adapter"] is not True or
                not projector_path.is_file()):
            raise ValueError(f"invalid legacy artifact: {run_dir}")
        if system not in dataset_cache:
            release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
            dataset_cache[system] = load_independent_dataset(system, release)
            raw_cache[system] = np.load(
                release / "data_store/processed" / system / "dataset.npz",
                allow_pickle=False)
        data = dataset_cache[system]
        projector = np.load(projector_path, allow_pickle=False)
        model = build_model(model_name, data, gamma_init=-8.0,
                            anchor_features=False)
        model.anchor_only = True
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(state, strict=True)
        model = model.double().eval()
        x = torch.as_tensor(data.x[data.test], dtype=torch.float64)
        y = torch.as_tensor(data.y[data.test], dtype=torch.float64)
        with torch.no_grad():
            prediction_std = model(x)
            replay_mse = float(torch.mean((prediction_std - y) ** 2))
        if not np.isclose(replay_mse, metrics["mse_std"], rtol=1e-8, atol=1e-12):
            raise ValueError(f"legacy MSE mismatch: {run_dir}")
        raw = raw_cache[system]
        physical_prediction = (prediction_std.detach().cpu().numpy() *
                               raw["z_scale"] + raw["z_mean"])
        physics = make_system(system)
        residuals = [float(np.linalg.norm(physics.residual(pred, q)) /
                          math.sqrt(physics.state_dimension))
                     for pred, q in zip(physical_prediction, raw["q"][data.test])]
        rows.append({"system": system, "bank_seed": bank, "train_seed": seed,
                     "rank": int(round(float(np.trace(projector)))),
                     "replayed_test_mse": replay_mse,
                     "saved_test_mse": metrics["mse_std"],
                     "relative_error": abs(replay_mse - metrics["mse_std"]) /
                                       max(abs(replay_mse), 1e-30),
                     "physical_residual_mean": float(np.mean(residuals)),
                     "physical_residual_sample_sd": float(np.std(residuals, ddof=1)),
                     "best_val": metrics["best_val"],
                     "best_epoch": metrics["best_epoch"],
                     "checkpoint_sha256": sha(checkpoint_path),
                     "metrics_sha256": sha(metrics_path)})
    rows.sort(key=lambda x: (x["system"], x["bank_seed"], x["train_seed"]))
    by_bank = []
    for system in config["systems"]:
        for bank in config["bank_seeds"]:
            members = [r for r in rows if r["system"] == system and r["bank_seed"] == bank]
            vals = [r["replayed_test_mse"] for r in members]
            by_bank.append({"system": system, "bank_seed": bank,
                            "rank": members[0]["rank"], "train_seed_count": len(vals),
                            "mse_mean": statistics.mean(vals),
                            "mse_sample_sd": statistics.stdev(vals),
                            "residual_mean": statistics.mean(
                                r["physical_residual_mean"] for r in members),
                            "residual_sample_sd": statistics.stdev(
                                r["physical_residual_mean"] for r in members)})
    by_system = []
    for system in config["systems"]:
        members = [r for r in by_bank if r["system"] == system]
        vals = [r["mse_mean"] for r in members]
        residuals = [r["residual_mean"] for r in members]
        by_system.append({"system": system, "bank_count": 3,
                          "training_seeds_per_bank": 3,
                          "ranks": ";".join(str(r["rank"]) for r in members),
                          "bank_mse_min": min(vals), "bank_mse_max": max(vals),
                          "bank_mse_sample_sd": statistics.stdev(vals),
                          "bank_mse_range_pct_of_grand_mean":
                              100 * (max(vals) - min(vals)) / statistics.mean(vals),
                          "bank_residual_min": min(residuals),
                          "bank_residual_max": max(residuals),
                          "bank_residual_range_pct_of_grand_mean":
                              100 * (max(residuals) - min(residuals)) /
                              statistics.mean(residuals)})
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    bank_table = table.with_name(table.stem + "_by_bank.csv")
    with bank_table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(by_bank[0]))
        writer.writeheader(); writer.writerows(by_bank)
    system_table = table.with_name(table.stem + "_by_system.csv")
    with system_table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(by_system[0]))
        writer.writeheader(); writer.writerows(by_system)
    report = {"status": "PASS_27_LEGACY_PATH_CHECKPOINT_REPLAY_NOT_PAPER_FAITHFUL",
              "jobs": 27, "bank_count": 9, "test_used_for_selection": False,
              "paper_faithful_result": False, "rho_pi_supervision_used": False,
              "rows": rows, "by_bank": by_bank, "by_system": by_system,
              "source_sha256": {"config": sha(config_path),
                                "launcher_summary": sha(summary_path),
                                "table": sha(table), "bank_table": sha(bank_table),
                                "system_table": sha(system_table),
                                "code": sha(Path(__file__))},
              "claim_boundary": "Complete legacy anchor-only path matrix with checkpoint replay. This directly diagnoses stability of the executed legacy implementation, not the paper-faithful layer-wise mechanism."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace, args.config, args.runs, args.out, args.table)
    print(json.dumps({"status": report["status"], "by_system": report["by_system"]}, indent=2))


if __name__ == "__main__":
    main()
