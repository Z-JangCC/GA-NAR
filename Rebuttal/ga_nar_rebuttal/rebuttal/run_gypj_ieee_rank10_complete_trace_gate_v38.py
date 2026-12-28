"""Run a fresh exact-trace geometry gate for the revised GypJ method."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator
from ganar.systems import make_system
from rebuttal.run_e06_joint_operator import ROOT
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_abok_v19_ieee_independent_gate import signal_ratio

CONFIG = ROOT / "configs/gypj_e06_ieee_rank10_complete_trace_gate_v38.json"
DATASET = ROOT / "data_store/processed/ieee118_acpf_v2/dataset.npz"
OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_EXACT_TRACE_GATE_V35"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_center_any(task: tuple) -> tuple[int, np.ndarray, float]:
    index, center, full_state, q_scale, z_scale, retained, directions = task
    system = make_system("ieee118_acpf")
    center_residual = float(np.linalg.norm(system.residual(full_state, center)) /
                            math.sqrt(system.state_dimension))
    if center_residual > 1e-8:
        raise ValueError(f"center {index} is not a solved physical state")
    probes = np.sqrt(len(center)) * np.eye(len(center))
    values = np.empty(len(directions), dtype=np.float64)
    for j, direction in enumerate(directions):
        scores, okay = response_scores_v2(
            system, full_state, center, q_scale, z_scale, retained,
            direction, .02, probes)
        if not okay or not np.isfinite(scores).all():
            raise ValueError(f"exact response failed at center {index}, direction {j}")
        values[j] = float(np.mean(scores))
    return index, values, center_residual


def response_bank(centers, states, q_scale, z_scale, retained, directions, workers):
    raw = np.full((len(centers), directions.shape[1]), np.nan, dtype=np.float64)
    residuals = np.full(len(centers), np.nan, dtype=np.float64)
    tasks = [(i, centers[i], states[i], q_scale, z_scale, retained, directions[i])
             for i in range(len(centers))]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(score_center_any, task) for task in tasks]
        for future in as_completed(futures):
            index, values, residual = future.result()
            raw[index] = values
            residuals[index] = residual
    if not np.isfinite(raw).all() or np.any(raw < 0) or not np.isfinite(residuals).all():
        raise ValueError("exact-trace response bank is incomplete")
    return raw, residuals


def audit_gate(config, global_scores, global_dirs, allocation_scores, rank, projector):
    n, d = global_dirs.shape[0], global_dirs.shape[-1]
    global_moment = np.einsum("nk,nki,nkj->ij", global_scores,
                              global_dirs, global_dirs) / n
    projected, eigenvalues, eigenvectors = project_response_operator(global_moment)
    _, mass_selected_rank, _ = extract_dominant_response_subspace(
        projected, mass=config["rank_mass_rule"])
    # The revised contract fixes rank 4 before this validation bank is read.
    # Record the free 80%-mass rank separately instead of changing the contract.
    basis = eigenvectors[:, :rank]
    estimated_projector = basis @ basis.T
    raw_operator = ((d + 2) * global_moment / np.trace(global_moment) - np.eye(d)) / 2
    e_proj = float(np.linalg.norm(projected - raw_operator) /
                   (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps))
    half = n // 2
    half_projectors = []
    for part in (slice(0, half), slice(half, n)):
        moment = np.einsum("nk,nki,nkj->ij", global_scores[part],
                           global_dirs[part], global_dirs[part]) / len(range(*part.indices(n)))
        half_projectors.append(project_response_operator(moment)[2][:, :rank])
    q_sub = float(np.linalg.norm(half_projectors[0].T @ half_projectors[1]) ** 2 / rank)
    # Independent direction halves with exact traces define the full-space rho signal.
    direction_half = global_scores.shape[1] // 2
    total_a = d * global_scores[:, :direction_half].mean(axis=1)
    total_b = d * global_scores[:, direction_half:].mean(axis=1)
    normalizer = float(np.mean(np.r_[total_a, total_b]))
    rho_a = total_a / (total_a + normalizer)
    rho_b = total_b / (total_b + normalizer)
    # Four dominant and four complement directions, split into two independent halves.
    if config.get("complete_orthonormal_bases") == 2:
        basis_width = d
        dominant_a = allocation_scores[:, :rank].mean(axis=1)
        complement_a = allocation_scores[:, rank:basis_width].mean(axis=1)
        dominant_b = allocation_scores[:, basis_width:basis_width + rank].mean(axis=1)
        complement_b = allocation_scores[:, basis_width + rank:2 * basis_width].mean(axis=1)
    else:
        alloc_half = allocation_scores.shape[1] // 2
        dominant_a = allocation_scores[:, :alloc_half // 2].mean(axis=1)
        complement_a = allocation_scores[:, alloc_half // 2:alloc_half].mean(axis=1)
        dominant_b = allocation_scores[:, alloc_half:alloc_half + alloc_half // 2].mean(axis=1)
        complement_b = allocation_scores[:, alloc_half + alloc_half // 2:].mean(axis=1)
    pi_a = rank * dominant_a / (rank * dominant_a + (d - rank) * complement_a)
    pi_b = rank * dominant_b / (rank * dominant_b + (d - rank) * complement_b)
    q_int = float(1 - np.mean(np.abs(rho_a - rho_b)))
    q_alloc = float(np.mean(np.sqrt(pi_a * pi_b) + np.sqrt((1 - pi_a) * (1 - pi_b))))
    values = {
        "E_proj": e_proj,
        "Q_sub": q_sub,
        "Q_int": q_int,
        "Q_alloc": q_alloc,
        "S_rho": signal_ratio(rho_a, rho_b),
        "S_pi": signal_ratio(pi_a, pi_b),
        "f_moment": 1.0,
        "f_alloc": 1.0,
        "g_R": float((eigenvalues[rank - 1] - eigenvalues[rank]) /
                      (eigenvalues[0] + 100 * np.finfo(np.float64).eps)),
        "E_sym": float(np.linalg.norm(estimated_projector - estimated_projector.T)),
        "E_idem": float(np.linalg.norm(estimated_projector @ estimated_projector - estimated_projector)),
        "E_trace": float(abs(np.trace(estimated_projector) - rank)),
        "source_projector_overlap": float(np.trace(projector @ estimated_projector) / rank),
        "free_mass_selected_rank": int(mass_selected_rank),
    }
    thresholds = config["thresholds"]
    passes = {
        "E_proj": values["E_proj"] <= thresholds["E_proj_max"],
        "Q_sub": values["Q_sub"] >= thresholds["Q_sub_min"],
        "Q_int": values["Q_int"] >= thresholds["Q_int_min"],
        "Q_alloc": values["Q_alloc"] >= thresholds["Q_alloc_min"],
        "S_rho": values["S_rho"] >= thresholds["S_rho_min"],
        "S_pi": values["S_pi"] >= thresholds["S_pi_min"],
        "f_moment": values["f_moment"] >= thresholds["coverage_min"],
        "f_alloc": values["f_alloc"] >= thresholds["coverage_min"],
        "g_R": values["g_R"] >= 0,
        "E_sym": values["E_sym"] <= thresholds["projector_error_max"],
        "E_idem": values["E_idem"] <= thresholds["projector_error_max"],
        "E_trace": values["E_trace"] <= thresholds["projector_error_max"],
    }
    return estimated_projector, values, passes


def run(output: Path):
    if output.exists():
        raise FileExistsError(output)
    config = json.loads(CONFIG.read_text())
    if config["status"] != "LOCKED_BEFORE_V38_PHYSICAL_RESPONSE_RESULTS":
        raise ValueError("V35 config is not locked")
    with np.load(DATASET, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
    excluded = set()
    excluded_hashes = {}
    for relative in config["excluded_geometry_banks"]:
        bank_path = ROOT / relative
        excluded_hashes[relative] = sha(bank_path)
        with np.load(bank_path, allow_pickle=False) as bank:
            excluded.update(bank["center_indices"].astype(int).tolist())
    eligible = np.asarray(sorted(set(train.tolist()) - excluded), dtype=int)
    indices = np.random.default_rng(config["center_seed"]).choice(
        eligible, config["center_count"], replace=False)
    if (len(np.unique(indices)) != config["center_count"] or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            set(indices.tolist()) & excluded):
        raise ValueError("V35 centers are not train-only and disjoint")
    centers = q[indices]
    states = np.empty((len(indices), len(retained) + len(removed)), dtype=np.float64)
    states[:, retained] = z[indices]
    states[:, removed] = fixed
    source_projector_path = ROOT / config["source_projector"]
    if source_projector_path.suffix == ".json":
        source_projector = np.asarray(json.loads(source_projector_path.read_text())["projector"], dtype=np.float64)
    else:
        with np.load(source_projector_path, allow_pickle=False) as source:
            source_projector = source["projector"].copy()
    d = centers.shape[1]
    rng = np.random.default_rng(config["global_direction_seed"])
    if config.get("complete_orthonormal_bases") == 2:
        global_dirs = np.empty((len(indices), 2 * d, d), dtype=np.float64)
        for i in range(len(indices)):
            q1, _ = np.linalg.qr(rng.normal(size=(d, d)))
            q2, _ = np.linalg.qr(rng.normal(size=(d, d)))
            global_dirs[i] = np.concatenate((q1.T, q2.T), axis=0)
        eigvals, eigvecs = np.linalg.eigh(source_projector)
        dominant_basis, complement_basis = eigvecs[:, eigvals > .5], eigvecs[:, eigvals <= .5]
        local_dirs = np.empty((len(indices), 2 * d, d), dtype=np.float64)
        local_rng = np.random.default_rng(config["allocation_direction_seed"])
        for i in range(len(indices)):
            qr1, _ = np.linalg.qr(local_rng.normal(size=(config["rank"], config["rank"])))
            qr2, _ = np.linalg.qr(local_rng.normal(size=(config["rank"], config["rank"])))
            qc1, _ = np.linalg.qr(local_rng.normal(size=(d - config["rank"], d - config["rank"])))
            qc2, _ = np.linalg.qr(local_rng.normal(size=(d - config["rank"], d - config["rank"])))
            local_dirs[i] = np.concatenate((qr1.T @ dominant_basis.T,
                                            qc1.T @ complement_basis.T,
                                            qr2.T @ dominant_basis.T,
                                            qc2.T @ complement_basis.T), axis=0)
    else:
        global_dirs = rng.normal(size=(len(indices), config["global_directions_per_center"], d))
        global_dirs /= np.linalg.norm(global_dirs, axis=-1, keepdims=True)
        latent = np.random.default_rng(config["allocation_direction_seed"]).normal(
            size=(len(indices), 2 * config["allocation_directions_per_subspace"], d))
        local_dirs = np.empty_like(latent)
        for sl, operator in ((slice(0, config["allocation_directions_per_subspace"]), source_projector),
                             (slice(config["allocation_directions_per_subspace"], None), np.eye(d) - source_projector)):
            local_dirs[:, sl] = latent[:, sl] @ operator.T
        local_dirs /= np.linalg.norm(local_dirs, axis=-1, keepdims=True)
    global_scores, global_residuals = response_bank(
        centers, states, q_scale, z_scale, retained, global_dirs, config["workers"])
    local_scores, local_residuals = response_bank(
        centers, states, q_scale, z_scale, retained, local_dirs, config["workers"])
    estimated_projector, values, passes = audit_gate(
        config, global_scores, global_dirs, local_scores, config["rank"], source_projector)
    output.mkdir(parents=True)
    global_path = output / "global_exact_bank.npz"
    local_path = output / "allocation_exact_bank.npz"
    np.savez_compressed(global_path, center_indices=indices, centers=centers,
                        directions=global_dirs, raw_scores=global_scores,
                        center_residuals=global_residuals)
    np.savez_compressed(local_path, center_indices=indices, directions=local_dirs,
                        raw_scores=local_scores, center_residuals=local_residuals)
    result = {
        "status": "PASS_GYPJ_IEEE_RANK10_COMPLETE_TRACE_GATE_V38" if all(passes.values())
                  else "FAIL_GYPJ_IEEE_RANK10_COMPLETE_TRACE_GATE_V38",
        "protocol_id": config["protocol_id"], "rank": config["rank"],
        "center_count": len(indices), "train_only": True,
        "disjoint_from_previous_banks": True,
        "global_directions_per_center": global_dirs.shape[1],
        "exact_parameter_trace_probes": d,
        "allocation_directions_total": local_dirs.shape[1],
        "values": values, "passes": passes, "thresholds": config["thresholds"],
        "all_numeric_pass": all(passes.values()),
        "max_center_physical_residual": float(max(global_residuals.max(), local_residuals.max())),
        "source_hashes": {"config": sha(CONFIG), "dataset": sha(DATASET),
                          "source_projector": sha(ROOT / config["source_projector"]),
                          "runner": sha(Path(__file__)),
                          "global_bank": sha(global_path), "allocation_bank": sha(local_path),
                          "excluded_banks": excluded_hashes},
        "test_used_for_selection": False,
        "gate_result_used_to_select_scale_or_rank": False,
        "original_appendix_j_certified": False,
        "claim_boundary": config["scope"],
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.out.resolve())
    print(json.dumps({"status": result["status"], "values": result["values"],
                      "passes": result["passes"]}, indent=2))


if __name__ == "__main__":
    main()
