"""Build a leakage-free paired deployable/privileged Table-4 comparison.

The old version used ``[u_j^T B_i u_j, b_{i,perp}, e_i]`` as features. Those
are the target components themselves, so a learned model was evaluated with
the answer in its input. This version uses a fixed, independent random
directional sketch ``q_k^T B_i q_k`` and a finite-direction trace estimate.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

# Prefer the working-tree NRGD implementation over any previously installed
# compatibility package while regenerating paper artifacts.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from implicit_surrogate.nrgd import (
    constant_target_metrics,
    evaluate_allocation_predictions,
    evaluate_allocation_router,
    fit_allocation_router,
    fit_best_allocation_router,
    fit_scalar_capacity_router,
    make_train_validation_indices,
)

SEEDS = {
    "synthetic": 2025,
    "ieee118_rich": 4321,
    "coupled_duffing": 6101,
    "allen_cahn_2d": 6102,
    "shallow_water_2d": 6103,
}
METHODS = [
    ("ga_nrl_geometry_router", "NRGD", "NRGD"),
    ("input_only_simplex_router", "Raw-input control", "Raw-input control"),
    ("random_geometry_router", "Random-projector control", "Random-projector control"),
    ("scalar_capacity_uniform_router", "Intensity-only control", "Intensity-only control"),
    ("constant_mean_target", "Mean-target control", "Mean-target control"),
]
ROUTER_SEEDS = (0, 1, 2)


def _fixed_probe_sketch(B: np.ndarray, basis: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return raw probes, an NRGD quadratic-form sketch, and trace proxy.

    The NRGD sketch is obtained by projecting the finite measurements onto
    the span of global modal quadratic forms in measurement space. It is an
    underdetermined estimate from the same raw probes, not the realized
    per-sample modal strengths used by the target.
    """
    rank = int(basis.shape[1])
    dimension = B.shape[1]
    # A finite but richer measurement budget is fixed before looking at
    # validation metrics; it remains far below the d(d+1)/2 entries of B.
    count = min(4 * int(rank), dimension)
    rng = np.random.default_rng(int(seed))
    Q = rng.normal(size=(dimension, count))
    Q /= np.linalg.norm(Q, axis=0, keepdims=True).clip(min=1e-12)
    energies = np.einsum("dk,nde,ek->nk", Q, B, Q)
    trace_hat = dimension * np.mean(energies, axis=1)
    measurements = np.asarray([np.outer(Q[:, k], Q[:, k]) for k in range(count)])
    modal_forms = np.asarray([np.outer(basis[:, j], basis[:, j]) for j in range(rank)])
    gram = np.einsum("kab,lab->kl", measurements, measurements)
    cross = np.einsum("jab,kab->jk", modal_forms, measurements)
    coefficients = np.linalg.solve(gram + 1e-8 * np.eye(count), cross.T)
    modal_estimate = energies @ coefficients
    raw = np.c_[np.maximum(energies, 0.0), np.maximum(trace_hat, 0.0)]
    ga_sketch = np.c_[np.maximum(modal_estimate, 0.0), np.maximum(trace_hat, 0.0)]
    return raw, ga_sketch, np.maximum(trace_hat, 0.0)


def _standardize(features: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    mu = features[train_idx].mean(axis=0, keepdims=True)
    sd = features[train_idx].std(axis=0, keepdims=True).clip(min=1e-12)
    return ((features - mu) / sd).astype(np.float32)


def _summary(values: list[dict[str, float]]) -> dict[str, float]:
    keys = ("allocation_mse", "capacity_mse", "capacity_r2", "fraction_nmse", "fraction_mean_correlation")
    out: dict[str, float] = {}
    for key in keys:
        array = np.asarray([float(row[key]) for row in values], dtype=float)
        out[key] = float(np.mean(array))
        out[f"{key}_std"] = float(np.std(array, ddof=1)) if len(array) > 1 else 0.0
    return out


def _row(benchmark: str, input_class: str, label: str, values: list[dict[str, float]]) -> dict[str, float | str]:
    return {"benchmark": benchmark, "input_class": input_class, "input": label, **_summary(values), "status": "RESOLVED"}


def main(root: str, output: str) -> int:
    rootp = Path(root)
    baseline = list(csv.DictReader((rootp / "baseline_comparison.csv").open(newline="")))
    rows: list[dict[str, float | str]] = []

    for index, (benchmark, system_seed) in enumerate(SEEDS.items()):
        artifact = np.load(rootp / "artifacts" / f"{benchmark}_allocation_target.npz")
        valid = artifact["valid_centers"].astype(bool)
        y = artifact["weights"][valid].astype(np.float32)
        deploy_x = artifact["standardized_inputs"][valid].astype(np.float32)
        B = np.load(rootp / "matched_probe_geometry" / benchmark / "local_geometry.npz")["B"][valid]
        rank = int(artifact["basis"].shape[1])
        geometry_eigenvalues = np.linalg.eigvalsh(0.5 * (B.mean(axis=0) + B.mean(axis=0).T))[::-1][:rank].astype(np.float32)
        train_idx, valid_idx = make_train_validation_indices(len(y), seed=17000 + system_seed + index)
        alpha_var = float(np.var(1.0 - y[valid_idx, 0]))

        raw_sketch, ga_sketch, trace_hat = _fixed_probe_sketch(B, artifact["basis"].astype(np.float32), seed=3919 + system_seed)
        probe_raw = _standardize(raw_sketch, train_idx)
        probe_ga = _standardize(ga_sketch, train_idx)
        trace_feature = _standardize(trace_hat[:, None], train_idx)

        for method, deploy_label, privileged_label in METHODS:
            deploy_values = []
            if method == "ga_nrl_geometry_router":
                # Refit NRGD on the exact same deployable x-only contract and
                # split as every other Table-4 method. Candidate selection is
                # validation-only and uses complete allocation MSE.
                for router_seed in ROUTER_SEEDS:
                    fit = fit_best_allocation_router(
                        deploy_x,
                        y,
                        seed=router_seed,
                        split_indices=(train_idx, valid_idx),
                        sensitivity_basis=artifact["basis"].astype(np.float32),
                        mode_eigenvalues=geometry_eigenvalues,
                    )
                    metrics = evaluate_allocation_router(fit.router, deploy_x[valid_idx], y[valid_idx])
                    deploy_values.append({
                        "allocation_mse": float(metrics["mse"]),
                        "capacity_mse": float(metrics["capacity_mse"]),
                        "capacity_r2": 1.0 - float(metrics["capacity_mse"]) / max(alpha_var, 1e-12),
                        "fraction_nmse": float(metrics["mode_fraction_normalized_mse"]),
                        "fraction_mean_correlation": float(metrics["mode_fraction_mean_correlation"]),
                    })
            else:
                for record in baseline:
                    if record["benchmark"] == benchmark and record["method"] == method:
                        deploy_values.append({
                            "allocation_mse": float(record["allocation_mse"]),
                            "capacity_mse": float(record["capacity_mse"]),
                            "capacity_r2": 1.0 - float(record["capacity_mse"]) / max(alpha_var, 1e-12),
                            "fraction_nmse": float(record["mode_fraction_normalized_mse"]),
                            "fraction_mean_correlation": float(record["mode_fraction_mean_correlation"]),
                        })
            rows.append(_row(benchmark, "Deployable input", deploy_label, deploy_values))

            privileged_values: list[dict[str, float]] = []
            for router_seed in ROUTER_SEEDS:
                if method == "ga_nrl_geometry_router":
                    features = probe_ga
                    fit = fit_best_allocation_router(features, y, seed=router_seed, split_indices=(train_idx, valid_idx))
                    metrics = evaluate_allocation_router(fit.router, features[valid_idx], y[valid_idx])
                elif method == "input_only_simplex_router":
                    # Same raw privileged sketch as NRGD, but without the
                    # quadratic-form reconstruction/geometry inductive bias.
                    fit = fit_best_allocation_router(probe_raw, y, seed=router_seed, split_indices=(train_idx, valid_idx))
                    metrics = evaluate_allocation_router(fit.router, probe_raw[valid_idx], y[valid_idx])
                elif method == "random_geometry_router":
                    shuffled = probe_raw.copy()
                    rng = np.random.default_rng(71000 + system_seed + router_seed)
                    for row_index in range(len(shuffled)):
                        shuffled[row_index, :-1] = shuffled[row_index, :-1][rng.permutation(shuffled.shape[1] - 1)]
                    fit = fit_allocation_router(shuffled, y, hidden_width=128, max_epochs=300, patience=30, seed=router_seed, split_indices=(train_idx, valid_idx), fraction_weight=10.0)
                    metrics = evaluate_allocation_router(fit.router, shuffled[valid_idx], y[valid_idx])
                elif method == "scalar_capacity_uniform_router":
                    model = fit_scalar_capacity_router(trace_feature, y, seed=router_seed, max_epochs=300, patience=30, hidden_width=128, split_indices=(train_idx, valid_idx))
                    prediction = model(torch.as_tensor(trace_feature[valid_idx], dtype=torch.float32)).detach().cpu().numpy()
                    metrics = evaluate_allocation_predictions(prediction, y[valid_idx])
                else:
                    prediction = np.repeat(constant_target_metrics(y[train_idx])[:1], len(valid_idx), axis=0)
                    metrics = evaluate_allocation_predictions(prediction, y[valid_idx])
                privileged_values.append({
                    "allocation_mse": float(metrics["mse"]),
                    "capacity_mse": float(metrics["capacity_mse"]),
                    "capacity_r2": 1.0 - float(metrics["capacity_mse"]) / max(alpha_var, 1e-12),
                    "fraction_nmse": float(metrics["mode_fraction_normalized_mse"]),
                    "fraction_mean_correlation": float(metrics["mode_fraction_mean_correlation"]),
                })
            rows.append(_row(benchmark, "Privileged geometry sketch", privileged_label, privileged_values))

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with out.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)
    privileged_path = out.with_name("table4_privileged_geometry_diagnostic.csv")
    with privileged_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows([row for row in rows if row["input_class"] == "Privileged geometry sketch"])
    print(f"wrote {len(rows)} paired rows to {out}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="results/ga_nrl_five")
    parser.add_argument("--output", default="paper_outputs/tables/table_nrgd_geometry_sketch.csv")
    args = parser.parse_args()
    raise SystemExit(main(args.root, args.output))
