"""Three-system full parameter-trace diagnostic under a frozen revised protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator
from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import signal_ratio


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_paths(root: Path, system: str):
    if system == "ieee118_acpf":
        return (root / "data_store/processed/ieee118_acpf_v2/dataset.npz",
                root / "data_store/geometry/ieee118_acpf_v2/geometry.npz")
    release = root.parents[1] / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store"
    return release / "processed" / system / "dataset.npz", release / "geometry" / system / "geometry.npz"


def task_score(task):
    system_name, slot, center, state, q_scale, z_scale, retained, directions = task
    system = make_system(system_name)
    probes = np.sqrt(len(center)) * np.eye(len(center))
    values = np.full(len(directions), np.nan)
    for j, direction in enumerate(directions):
        if system_name == "ieee118_acpf":
            scores, valid = response_scores_v2(system, state, center, q_scale,
                                                z_scale, retained, direction, .02, probes)
        else:
            scores, valid = estimate_standardized_response_scores(
                system, state, center, q_scale, z_scale, direction, .02, probes)
        if not valid:
            raise ValueError(f"full trace response failed: {system_name}/{slot}/{j}")
        values[j] = float(np.mean(scores))
    residual = float(np.linalg.norm(system.residual(state, center)) /
                     math.sqrt(system.state_dimension))
    return slot, values, residual


def analyze(scores: np.ndarray, directions: np.ndarray, mass: float) -> dict:
    n, d = scores.shape
    moment = np.einsum("nk,nki,nkj->ij", scores, np.broadcast_to(directions, (n, d, d)),
                       np.broadcast_to(directions, (n, d, d))) / n
    # directions is encoded as the identity basis for every center, so use diagonal scores.
    moment = np.diag(scores.mean(axis=0))
    projected, simplex_values, _ = project_response_operator(moment)
    projector, rank, eigenvalues = extract_dominant_response_subspace(projected, mass=mass)
    half = n // 2
    half_projectors = []
    half_errors = []
    raw_operator = ((d + 2) * (moment / (np.trace(moment) + 1e-300)) - np.eye(d)) / 2
    e_proj = float(np.linalg.norm(projected - raw_operator) /
                   (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps))
    for part in (slice(0, half), slice(half, n)):
        part_moment = np.diag(scores[part].mean(axis=0))
        part_projected, _, _ = project_response_operator(part_moment)
        part_p, part_rank, _ = extract_dominant_response_subspace(part_projected, mass=mass)
        half_projectors.append((part_p, part_rank))
        half_errors.append(float(np.linalg.norm(part_projected -
                                                ((d + 2) * part_moment / (np.trace(part_moment) + 1e-300) - np.eye(d)) / 2) /
                                (np.linalg.norm(part_projected) + 1e-300)))
    common_rank = min(rank, half_projectors[0][1], half_projectors[1][1])
    q_sub = float(np.trace(half_projectors[0][0] @ half_projectors[1][0]) /
                  max(common_rank, 1))
    # Compare response intensity and allocation across independent center halves.
    intensity = scores.mean(axis=1)
    rho_a, rho_b = intensity[:half], intensity[half:half + len(intensity) - half]
    m = min(len(rho_a), len(rho_b))
    s_rho = signal_ratio(rho_a[:m], rho_b[:m])
    return {"dimension": d, "rank": rank, "captured_mass": float(eigenvalues[:rank].sum() / (eigenvalues.sum() + 1e-300)),
            "E_proj": e_proj, "Q_sub": q_sub, "half_projection_errors": half_errors,
            "S_rho_center_halves": s_rho, "simplex_negative_mass": float(np.sum(np.minimum(simplex_values, 0))),
            "projector": projector.tolist(), "eigenvalues": eigenvalues.tolist()}


def run(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_Q2_FULL_PARAMETER_TRACE_GATE_V16" or
            config["status"] != "LOCKED_BEFORE_THREE_SYSTEM_FULL_TRACE" or
            config["systems"] != ["ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"] or
            config["rank_mass_rule"] != .8 or config["scale"] != .02 or
            config["test_data_used"] or config["model_training_started"] or config["appendix_j_certified"]):
        raise ValueError("V16 protocol changed")
    if (output / "summary.json").is_file():
        raise FileExistsError("V16 output exists; inspect before restart")
    output.mkdir(parents=True, exist_ok=True)
    system_reports = {}
    started_all = time.perf_counter()
    for system_name in config["systems"]:
        dataset_path, geometry_path = source_paths(root, system_name)
        existing_bank = output / f"{system_name}_full_trace.npz"
        if existing_bank.is_file():
            with np.load(existing_bank, allow_pickle=False) as cached:
                cached_centers = cached["centers"]
                cached_scores = cached["scores"]
                cached_residuals = cached["residuals"]
                cached_directions = cached["directions"]
            cached_report = analyze(cached_scores, cached_directions, config["rank_mass_rule"])
            cached_report.update({"center_count": len(cached_centers),
                                  "max_center_residual": float(cached_residuals.max()),
                                  "wall_sec": 0.0,
                                  "dataset_sha256": sha(dataset_path),
                                  "geometry_sha256": sha(geometry_path),
                                  "resumed_from_existing_bank": True})
            system_reports[system_name] = cached_report
            print(f"V16 reused completed bank: {system_name}", flush=True)
            continue
        with np.load(dataset_path, allow_pickle=False) as data:
            q_scale, z_scale = data["q_scale"], data["z_scale"]
            retained = (data["retained_output_indices"].astype(int)
                        if system_name == "ieee118_acpf" else None)
            train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        with np.load(geometry_path, allow_pickle=False) as geometry:
            centers = geometry["centers"]
            states = geometry["states"]
        if len(centers) != config["center_counts"][system_name] or not np.isin(
                np.arange(len(centers)), np.arange(len(centers))).all():
            raise ValueError(f"unexpected geometry center count: {system_name}")
        d = centers.shape[1]
        directions = np.eye(d)
        scores = np.full((len(centers), d), np.nan)
        residuals = np.full(len(centers), np.nan)
        tasks = [(system_name, i, centers[i], states[i], q_scale, z_scale, retained, directions)
                 for i in range(len(centers))]
        started = time.perf_counter()
        with ProcessPoolExecutor(max_workers=32) as pool:
            futures = [pool.submit(task_score, task) for task in tasks]
            done = 0
            for future in as_completed(futures):
                index, values, residual = future.result()
                scores[index], residuals[index] = values, residual
                done += 1
                if done % max(1, len(centers) // 8) == 0:
                    print(f"V16 {system_name}: {done}/{len(centers)}", flush=True)
        if not np.isfinite(scores).all() or np.nanmax(residuals) > 1e-8:
            raise ValueError(f"V16 invalid physical bank: {system_name}")
        report = analyze(scores, directions, config["rank_mass_rule"])
        report.update({"center_count": len(centers), "max_center_residual": float(residuals.max()),
                       "wall_sec": time.perf_counter() - started,
                       "dataset_sha256": sha(dataset_path), "geometry_sha256": sha(geometry_path)})
        np.savez_compressed(output / f"{system_name}_full_trace.npz", centers=centers,
                            scores=scores, residuals=residuals, directions=directions)
        system_reports[system_name] = report
    summary = {"status": "LRKZ_Q2_V16_FULL_TRACE_THREE_SYSTEM_DIAGNOSTIC_NOT_GATE",
               "protocol_id": config["protocol_id"], "systems": system_reports,
               "test_data_used": False, "model_training_started": False,
               "appendix_j_certified": False, "wall_sec": time.perf_counter() - started_all,
               "source_hashes": {"config": sha(config_path), "code": sha(Path(__file__))},
               "scope": "All-parameter orthogonal finite-scale response traces on frozen train-only geometry centers. This revised diagnostic does not replace the submitted stochastic Appendix J gate and no training is authorized by this artifact."}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "systems": result["systems"]}, indent=2))


if __name__ == "__main__":
    main()
