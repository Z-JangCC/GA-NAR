"""Independently verify fixed-rank ABok center-bank model outcomes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics
from pathlib import Path

import numpy as np

from ganar.systems import make_system

from rebuttal.run_e04r_fixed_rank import EXPERIMENT, STATUS, prepare


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_path(workspace: Path, system: str) -> Path:
    if system == "ieee118_acpf":
        return (workspace / "Rebuttal/ga_nar_rebuttal/data_store/processed/"
                "ieee118_acpf_v2/dataset.npz")
    return (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" /
            system / "dataset.npz")


def verify(workspace: Path, config_path: Path, runs: Path,
           output: Path, table: Path, bank_table: Path, system_table: Path) -> dict:
    workspace, config_path, runs = (path.resolve() for path in
                                    (workspace, config_path, runs))
    config, jobs = prepare(workspace, config_path)
    summary_path = runs / EXPERIMENT / "summary.json"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] != STATUS or summary["completed"] != 27 or
            summary["failures"] or summary["config_sha256"] != sha(config_path) or
            summary["test_used_for_selection"] or summary["paper_faithful_result"]):
        raise ValueError("fixed-rank training matrix is not complete")
    stored = {(r["system"], r["bank_seed"], r["train_seed"])
              for r in summary["results"]}
    expected = {(j["system"], j["bank_seed"], j["train_seed"]) for j in jobs}
    if stored != expected or len(summary["results"]) != 27:
        raise ValueError("fixed-rank summary has missing or duplicated jobs")
    cached = {}
    rows = []
    for job in jobs:
        system, bank_seed, seed = (job[key] for key in
                                   ("system", "bank_seed", "train_seed"))
        run_dir = runs / EXPERIMENT / system / str(bank_seed) / str(seed)
        metrics_path = run_dir / "metrics.json"
        vectors_path = run_dir / "predictions_test.npz"
        checkpoint_path = run_dir / "checkpoint.pt"
        lock_path = run_dir / "source_lock.json"
        metrics = json.loads(metrics_path.read_text())
        lock = json.loads(lock_path.read_text())
        if (metrics["experiment_id"] != EXPERIMENT or
                metrics["gate_status"] != STATUS or
                metrics["system"] != system or metrics["seed"] != seed or
                metrics["activation"] != job["activation"] or
                metrics["test_used_for_selection"] or
                metrics["rho_pi_supervision_used"] or
                metrics["scientific_performance_result"] or
                metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                metrics["vectors_sha256"] != sha(vectors_path) or
                lock["response_bank_sha256"] != job["bank_sha256"] or
                lock["rank_archive_sha256"] != job["archive_sha256"] or
                lock["fixed_rank"] != job["rank"] or
                lock["config_sha256"] != sha(config_path)):
            raise ValueError(f"invalid fixed-rank run: {run_dir}")
        projector = np.load(run_dir / "projector.npy", allow_pickle=False)
        if not np.allclose(projector, job["projector"], rtol=0, atol=1e-10):
            raise ValueError(f"projector changed after lock: {run_dir}")
        if system not in cached:
            path = dataset_path(workspace, system)
            with np.load(path, allow_pickle=False) as saved:
                cached[system] = {key: saved[key] for key in saved.files}
            if metrics["dataset_sha256"] != sha(path):
                raise ValueError(f"dataset hash mismatch: {system}")
        data = cached[system]
        test = data["test"].astype(int)
        with np.load(vectors_path, allow_pickle=False) as saved:
            indices = saved["test_index"].astype(int)
            prediction_std = saved["prediction_std"].astype(np.float64)
            physical = saved["physical_prediction"].astype(np.float64)
        if not np.array_equal(indices, test):
            raise ValueError(f"test order mismatch: {run_dir}")
        target_std = ((data["z"][test] - data["z_mean"]) /
                      data["z_scale"]).astype(np.float32)
        mse = float(np.mean((prediction_std - target_std) ** 2))
        if not np.isclose(mse, metrics["standardized_test_mse"], rtol=1e-9, atol=1e-12):
            raise ValueError(f"test MSE mismatch: {run_dir}")
        if system == "ieee118_acpf":
            full = np.empty((len(physical), int(data["original_output_dimension"])))
            full[:, data["retained_output_indices"].astype(int)] = physical
            full[:, data["removed_output_indices"].astype(int)] = data["fixed_output_values"]
            physical = full
        physics = make_system(system)
        residual = statistics.mean(
            float(np.linalg.norm(physics.residual(pred, q)) /
                  math.sqrt(physics.state_dimension))
            for pred, q in zip(physical, data["q"][test]))
        rows.append({"system": system, "bank_seed": bank_seed,
                     "train_seed": seed, "fixed_rank": job["rank"],
                     "standardized_test_mse": mse,
                     "physical_residual_mean": residual,
                     "best_val_loss": metrics["best_val_loss"],
                     "training_wall_sec": metrics["training_wall_sec"],
                     "metrics_sha256": sha(metrics_path),
                     "checkpoint_sha256": sha(checkpoint_path),
                     "prediction_vectors_sha256": sha(vectors_path)})
    rows.sort(key=lambda r: (r["system"], r["bank_seed"], r["train_seed"]))
    by_bank = []
    for system in config["systems"]:
        for bank in config["bank_seeds"]:
            members = [r for r in rows if r["system"] == system and
                       r["bank_seed"] == bank]
            by_bank.append({"system": system, "bank_seed": bank,
                            "fixed_rank": config["fixed_rank"][system],
                            "training_seeds": len(members),
                            "mse_mean": statistics.mean(
                                r["standardized_test_mse"] for r in members),
                            "mse_sample_sd": statistics.stdev(
                                r["standardized_test_mse"] for r in members),
                            "residual_mean": statistics.mean(
                                r["physical_residual_mean"] for r in members),
                            "residual_sample_sd": statistics.stdev(
                                r["physical_residual_mean"] for r in members)})
    by_system = []
    for system in config["systems"]:
        members = [r for r in by_bank if r["system"] == system]
        mse = [r["mse_mean"] for r in members]
        residual = [r["residual_mean"] for r in members]
        projectors = {job["bank_seed"]: job["projector"] for job in jobs
                      if job["system"] == system}
        overlaps = [float(np.trace(projectors[a] @ projectors[b]) /
                          config["fixed_rank"][system])
                    for a, b in itertools.combinations(config["bank_seeds"], 2)]
        by_system.append({"system": system, "fixed_rank": config["fixed_rank"][system],
                          "bank_count": 3, "training_seeds_per_bank": 3,
                          "projector_overlap_min": min(overlaps),
                          "projector_overlap_max": max(overlaps),
                          "bank_mse_min": min(mse), "bank_mse_max": max(mse),
                          "bank_mse_range_pct_of_grand_mean":
                              100 * (max(mse) - min(mse)) / statistics.mean(mse),
                          "bank_residual_min": min(residual),
                          "bank_residual_max": max(residual),
                          "bank_residual_range_pct_of_grand_mean":
                              100 * (max(residual) - min(residual)) / statistics.mean(residual)})
    for path, values in ((table, rows), (bank_table, by_bank),
                         (system_table, by_system)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    report = {"status": "PASS_27_FIXED_RANK_EXPLORATORY_RUNS_NOT_PAPER_CLAIM",
              "runs": 27, "bank_count": 9, "test_used_for_selection": False,
              "paper_faithful_result": False, "rho_pi_supervision_used": False,
              "by_bank": by_bank, "by_system": by_system,
              "source_sha256": {"config": sha(config_path),
                                "training_summary": sha(summary_path),
                                "per_seed_table": sha(table),
                                "bank_table": sha(bank_table),
                                "system_table": sha(system_table),
                                "code": sha(Path(__file__))},
              "claim_boundary": "Same fixed archived rank across three independently sampled train-only banks per system, but no certified local geometry targets or Appendix J gate."}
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
    parser.add_argument("--bank-table", type=Path, required=True)
    parser.add_argument("--system-table", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.workspace, args.config, args.runs, args.out, args.table,
                    args.bank_table, args.system_table)
    print(json.dumps({"status": report["status"],
                      "by_system": report["by_system"]}, indent=2))


if __name__ == "__main__":
    main()
