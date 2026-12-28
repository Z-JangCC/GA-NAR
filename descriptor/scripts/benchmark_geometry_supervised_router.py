"""Retrain/evaluate the explicit geometry-supervised deployable router."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from implicit_surrogate.ga_nrl import evaluate_allocation_router, fit_allocation_router, make_train_validation_indices

SEEDS = {"synthetic": 2025, "ieee118_rich": 4321, "coupled_duffing": 6101, "allen_cahn_2d": 6102, "shallow_water_2d": 6103}


def main(root: str, output: str) -> int:
    source = Path(root); rows = []
    for index, benchmark in enumerate(SEEDS):
        artifact = np.load(source / "artifacts" / f"{benchmark}_allocation_target.npz")
        metadata = json.loads((source / "artifacts" / f"{benchmark}_allocation_target.npz.metadata.json").read_text())
        valid = artifact["valid_centers"].astype(bool)
        x = artifact["standardized_inputs"].astype(np.float32)[valid]
        y = artifact["weights"].astype(np.float32)[valid]
        components = np.concatenate([artifact["mode_strengths"], artifact["complement_strength"][:, None]], axis=1)[valid]
        mean_strength = float(metadata["mean_strength"])
        geometry_targets = np.concatenate([components / max(mean_strength, 1e-12), artifact["total_strength"][valid, None] / max(mean_strength, 1e-12)], axis=1).astype(np.float32)
        train_idx, valid_idx = make_train_validation_indices(len(x), seed=17000 + SEEDS[benchmark] + index)
        for seed in (0, 1, 2):
            fit = fit_allocation_router(x, y, hidden_width=128, max_epochs=300, patience=30, seed=seed, sensitivity_basis=artifact["basis"], mode_eigenvalues=np.ones(artifact["basis"].shape[1], dtype=np.float32), split_indices=(train_idx, valid_idx), geometry_targets=geometry_targets, geometry_supervision=True)
            metrics = evaluate_allocation_router(fit.router, x[valid_idx], y[valid_idx])
            rows.append({"benchmark": benchmark, "seed": seed, "method": "geometry_supervised_router", "status": fit.status, "allocation_mse": metrics["mse"], "capacity_mse": metrics["capacity_mse"], "mode_fraction_mse": metrics["mode_fraction_mse"], "mode_fraction_normalized_mse": metrics["mode_fraction_normalized_mse"], "mode_fraction_r2": metrics["mode_fraction_r2"], "mode_fraction_mean_correlation": metrics["mode_fraction_mean_correlation"], "train_loss": fit.train_loss, "validation_loss": fit.validation_loss})
    out = Path(output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0])); writer.writeheader(); writer.writerows(rows)
    print("benchmark,allocation_mse,capacity_mse,mode_fraction_mse,mode_fraction_r2,mode_fraction_mean_correlation")
    for benchmark in SEEDS:
        q = [r for r in rows if r["benchmark"] == benchmark]
        print(benchmark, *(f"{np.mean([float(r[k]) for r in q]):.8g}" for k in ("allocation_mse", "capacity_mse", "mode_fraction_mse", "mode_fraction_r2", "mode_fraction_mean_correlation")), sep=",")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--root", default="results/ga_nrl_five"); parser.add_argument("--output", default="results/ga_nrl_five/geometry_supervised_router.csv"); args = parser.parse_args(); raise SystemExit(main(args.root, args.output))
