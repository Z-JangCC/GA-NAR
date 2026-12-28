"""Physical allocation targets recomputed under three frozen random projectors."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rebuttal.run_lrkz_q2_exact_trace_holdout import score_center, sha


def score_job(task):
    slot, center_id, q, z, q_scale, z_scale, retained, directions = task
    _, values, residual = score_center((center_id, q, z, q_scale, z_scale,
                                        retained, directions))
    return slot, center_id, values, residual


def build(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_Q4_IEEE_RANDOM_PROJECTOR_EXACT_TARGETS_V14" or
            config["status"] != "LOCKED_BEFORE_RANDOM_TARGET_CONSTRUCTION" or
            config["model_seeds"] != [0, 1, 2] or
            config["random_projector_seeds"] != [202611080, 202611081, 202611082] or
            config["rank"] != 5 or config["centers"] != 1024 or
            config["scale"] != .02 or config["directions_per_center"] != 99 or
            config["exact_parameter_trace_probes"] != 99 or config["workers"] != 32 or
            config["test_data_used"] or config["appendix_j_certified"]):
        raise ValueError("random-projector target protocol changed")
    paths = {key: root / config[key] for key in
             ("dataset", "physical_targets", "physical_response_bank",
              "physical_target_verification")}
    verified = json.loads(paths["physical_target_verification"].read_text())
    if (verified["status"] != "PASS_E04J_IEEE_V8_EXACT_TRACE_TRAIN_TARGETS_NOT_CERTIFIED" or
            verified["source_hashes"]["geometry_targets"] != sha(paths["physical_targets"]) or
            verified["source_hashes"]["response_bank"] != sha(paths["physical_response_bank"]) or
            verified["test_data_used"] or verified["full_appendix_j_certified"]):
        raise ValueError("physical target source not verified")
    with np.load(paths["physical_targets"], allow_pickle=False) as source:
        ids, centers, rho = source["center_indices"].astype(int), source["centers"], source["rho"]
        physical_projector = source["projector"]
    with np.load(paths["physical_response_bank"], allow_pickle=False) as source:
        physical_scores = source["directional_frobenius_scores"]
    with np.load(paths["dataset"], allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    if (not np.isin(ids, train).all() or np.intersect1d(ids, val).size or
            np.intersect1d(ids, test).size or not np.array_equal(centers, q[ids])):
        raise ValueError("random-projector target centers are not train-only")
    states = np.empty((1024, 181))
    states[:, retained] = z[ids]
    states[:, removed] = fixed
    projectors, directions = [], []
    for random_seed in config["random_projector_seeds"]:
        basis, _ = np.linalg.qr(np.random.default_rng(random_seed).normal(size=(99, 99)))
        projector = basis[:, :5] @ basis[:, :5].T
        if (not np.allclose(projector @ projector, projector, rtol=0, atol=1e-12) or
                not np.isclose(np.trace(projector), 5, atol=1e-10) or
                np.trace(projector @ physical_projector) / 5 > .5):
            raise ValueError("rank-matched random projector invalid or too aligned")
        projectors.append(projector)
        directions.append(basis.T)
    projectors = np.asarray(projectors)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("random projector bank already exists; verify before restart")
    output.mkdir(parents=True, exist_ok=True)
    tasks = [(slot, i, centers[i], states[i], q_scale, z_scale, retained, directions[slot])
             for slot in range(3) for i in range(1024)]
    raw = np.full((3, 1024, 99), np.nan)
    center_residuals = np.full((3, 1024), np.nan)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(score_job, task) for task in tasks]
        completed = 0
        for future in as_completed(futures):
            slot, i, values, residual = future.result()
            raw[slot, i], center_residuals[slot, i] = values, residual
            completed += 1
            if completed % 256 == 0:
                print(f"random-projector exact trace {completed}/3072", flush=True)
    wall = time.perf_counter() - started
    if not np.isfinite(raw).all() or np.any(raw < 0):
        raise ValueError("random-projector physical responses incomplete")
    totals = raw.sum(axis=2)
    physical_total = physical_scores.sum(axis=1)
    relative_total_difference = np.abs(totals - physical_total) / (np.abs(physical_total) + 1e-12)
    tau_r, tau_c = raw[:, :, :5].sum(axis=2), raw[:, :, 5:].sum(axis=2)
    pi = np.stack((tau_r / totals, tau_c / totals), axis=-1)
    target_path = output / "random_projector_targets.npz"
    np.savez_compressed(target_path, center_indices=ids, centers=centers,
                        projectors=projectors, directions=np.asarray(directions),
                        directional_frobenius_scores=raw, rho=rho, pi=pi,
                        center_residuals=center_residuals)
    report = {"status": "LRKZ_Q4_V14_RANDOM_PROJECTOR_EXACT_TARGETS_EXPLORATORY",
              "model_seeds": config["model_seeds"],
              "random_projector_seeds": config["random_projector_seeds"],
              "centers": 1024, "rank": 5,
              "mean_pi_dominant_by_seed": pi[:, :, 0].mean(axis=1).tolist(),
              "sample_sd_pi_dominant_by_seed": pi[:, :, 0].std(axis=1, ddof=1).tolist(),
              "max_relative_total_trace_difference_from_physical_basis": float(relative_total_difference.max()),
              "mean_relative_total_trace_difference_from_physical_basis": float(relative_total_difference.mean()),
              "max_center_physical_residual": float(center_residuals.max()),
              "physical_response_wall_sec": wall,
              "test_data_used": False, "appendix_j_certified": False,
              "source_hashes": {**{key: sha(path) for key, path in paths.items()},
                                "config": sha(config_path), "targets": sha(target_path),
                                "scoring_code": sha(Path(score_center.__code__.co_filename)),
                                "code": sha(Path(__file__))},
              "scope": "Three prespecified rank-5 random orthogonal projectors; local pi is recomputed from real exact traces on the same train-only centers. The physical rho target is held identical. Revised estimator and failed original gate make this exploratory."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "mean_pi_dominant_by_seed",
                       "max_relative_total_trace_difference_from_physical_basis",
                       "physical_response_wall_sec")}, indent=2))


if __name__ == "__main__":
    main()
