"""Upper-bound diagnostic: route from the realized local geometry summary.

This is not a deployable GA-NRL input.  It answers whether the allocation
target is learnable once the indirect ``x -> B -> pi`` bottleneck is removed.
"""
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


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main(root: str, output: str) -> int:
    source = Path(root)
    rows: list[dict] = []
    for index, benchmark in enumerate(SEEDS):
        artifact = np.load(source / "artifacts" / f"{benchmark}_allocation_target.npz")
        target = artifact["weights"].astype(np.float32)
        valid = artifact["valid_centers"].astype(bool) & np.isfinite(target).all(axis=1)
        mode_strengths = artifact["mode_strengths"].astype(np.float32)
        complement = artifact["total_strength"].astype(np.float32)[:, None] - mode_strengths.sum(axis=1, keepdims=True)
        geometry_inputs = np.concatenate([mode_strengths, complement, artifact["total_strength"].astype(np.float32)[:, None]], axis=1)
        x, y = geometry_inputs[valid], target[valid]
        train_idx, valid_idx = make_train_validation_indices(len(x), seed=17000 + SEEDS[benchmark] + index)
        x_mean = x[train_idx].mean(axis=0, keepdims=True)
        x_scale = x[train_idx].std(axis=0, keepdims=True)
        x_scale = np.where(x_scale > 1e-10, x_scale, 1.0)
        x = (x - x_mean) / x_scale
        for seed in (0, 1, 2):
            fit = fit_allocation_router(x, y, hidden_width=128, max_epochs=300, patience=30, seed=seed, split_indices=(train_idx, valid_idx))
            metrics = evaluate_allocation_router(fit.router, x[valid_idx], y[valid_idx])
            rows.append({"benchmark": benchmark, "seed": seed, "method": "realized_geometry_input_oracle", "status": fit.status, "train_loss": fit.train_loss, "validation_loss": fit.validation_loss, "allocation_mse": metrics["mse"], "capacity_mse": metrics["capacity_mse"], "mode_fraction_mse": metrics["mode_fraction_mse"], "mode_fraction_normalized_mse": metrics["mode_fraction_normalized_mse"], "mode_fraction_r2": metrics["mode_fraction_r2"], "mode_fraction_mean_correlation": metrics["mode_fraction_mean_correlation"], "centers": int(valid.sum()), "input_dimension": int(x.shape[1])})
    write_rows(Path(output) / "geometry_oracle.csv", rows)
    summary = {}
    for benchmark in SEEDS:
        current = [row for row in rows if row["benchmark"] == benchmark]
        summary[benchmark] = {key: float(np.mean([float(row[key]) for row in current])) for key in ("allocation_mse", "capacity_mse", "mode_fraction_mse", "mode_fraction_normalized_mse", "mode_fraction_r2", "mode_fraction_mean_correlation")}
    (Path(output) / "geometry_oracle_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/ga_nrl_fixed_nominal")
    parser.add_argument("--output", default="results/ga_nrl_fixed_nominal")
    args = parser.parse_args()
    raise SystemExit(main(args.root, args.output))
