"""Independent revised numeric geometry gate for Kuramoto and heat FEM."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.nrgd.dominant_subspace import (
    extract_dominant_response_subspace, project_response_operator)
from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system
from rebuttal.run_abok_v19_ieee_independent_gate import signal_ratio


SYSTEMS = ("kuramoto64", "nonlinear_heat_fem")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def response_chunk(task: tuple) -> tuple[int, np.ndarray, np.ndarray]:
    system_name, offset, centers, states, q_scale, z_scale, directions, hutch, scale = task
    system = make_system(system_name)
    values = np.full((len(centers), directions.shape[1], hutch.shape[1]), np.nan)
    valid = np.zeros((len(centers), directions.shape[1]), dtype=bool)
    for center_index, (q, z) in enumerate(zip(centers, states)):
        for direction_index, direction in enumerate(directions[center_index]):
            scores, okay = estimate_standardized_response_scores(
                system, z, q, q_scale, z_scale, direction, scale, hutch[center_index])
            if okay and np.isfinite(scores).all():
                values[center_index, direction_index] = scores
                valid[center_index, direction_index] = True
    return offset, values, valid


def response_bank(system: str, centers: np.ndarray, states: np.ndarray,
                  q_scale: np.ndarray, z_scale: np.ndarray,
                  directions: np.ndarray, hutch: np.ndarray,
                  scale: float, workers: int, chunk_size: int) -> tuple:
    raw = np.full((len(centers), directions.shape[1], hutch.shape[1]), np.nan)
    valid = np.zeros((len(centers), directions.shape[1]), dtype=bool)
    tasks = [(system, offset, centers[offset:offset + chunk_size],
              states[offset:offset + chunk_size], q_scale, z_scale,
              directions[offset:offset + chunk_size],
              hutch[offset:offset + chunk_size], scale)
             for offset in range(0, len(centers), chunk_size)]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(response_chunk, task) for task in tasks]
        for future in as_completed(futures):
            offset, values, okay = future.result()
            raw[offset:offset + len(values)] = values
            valid[offset:offset + len(values)] = okay
    return raw, valid, time.perf_counter() - started


def selected_centers(workspace: Path, root: Path, config: dict, system: str) -> tuple:
    release = workspace / config["source_release"] / "data_store"
    dataset_path = release / "processed" / system / "dataset.npz"
    archived_path = release / "geometry" / system / "geometry.npz"
    v21_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
    v26_path = root / "rebuttal_runs/LRKZ_GEOMETRY_EXPANSION_V26" / system / "targets.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    old_rows = set()
    for path in (archived_path, v21_path, v26_path):
        with np.load(path, allow_pickle=False) as old:
            old_rows.update(row.tobytes() for row in np.ascontiguousarray(old["centers"]))
    eligible = np.asarray([index for index in train
                           if q[index].tobytes() not in old_rows], dtype=int)
    count = config["center_count"]
    if len(eligible) < count:
        raise ValueError(f"V50 {system} lacks disjoint train centers")
    indices = np.random.default_rng(
        config["center_seed_by_system"][system]).choice(eligible, count, replace=False)
    centers = q[indices]
    if (len(np.unique(indices)) != count or
            any(row.tobytes() in old_rows for row in np.ascontiguousarray(centers)) or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size):
        raise ValueError(f"V50 {system} center selection overlaps existing banks or val/test")
    return {
        "dataset_path": dataset_path, "archived_path": archived_path,
        "v21_path": v21_path, "v26_path": v26_path,
        "indices": indices, "centers": centers, "states": z[indices],
        "q_scale": q_scale, "z_scale": z_scale,
        "eligible_count": len(eligible), "excluded_count": len(old_rows),
    }


def run(workspace: Path, root: Path, config_path: Path, output: Path,
        system: str, dry_run: bool) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_KURAMOTO_HEAT_INDEPENDENT_REVISED_NUMERIC_GATE_V50" or
            config["status"] != "LOCKED_BEFORE_V50_PHYSICAL_RESPONSE_RESULTS" or
            config["systems"] != list(SYSTEMS) or system not in SYSTEMS or
            config["center_count"] != 512 or
            config["global_directions_per_center"] !=
            {"kuramoto64": 256, "nonlinear_heat_fem": 64} or
            config["global_hutchinson_probes_per_center"] !=
            {"kuramoto64": 8, "nonlinear_heat_fem": 16} or
            config["allocation_directions_per_subspace"] != 4 or
            config["allocation_hutchinson_probes_per_center"] != 128 or
            config["scale"] != .02 or config["rank_mass_rule"] != .8 or
            config["workers"] != 32 or config["chunk_size"] != 8 or
            config["supervised_validation_or_test_inputs_used"] or
            config["gate_result_used_to_select_scale_or_rank"] or
            not config["no_model_training_or_test_selection"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V50 revised gate protocol changed")
    source = selected_centers(workspace, root, config, system)
    source_hashes = {
        "config": sha(config_path),
        "dataset": sha(source["dataset_path"]),
        "archived_geometry": sha(source["archived_path"]),
        "v21_targets": sha(source["v21_path"]),
        "v26_targets": sha(source["v26_path"]),
        "code": sha(Path(__file__)),
    }
    if dry_run:
        return {
            "status": "LRKZ_V50_DRY_RUN", "system": system,
            "center_count": len(source["indices"]),
            "excluded_count": source["excluded_count"],
            "eligible_count": source["eligible_count"],
            "center_indices_sha256": hashlib.sha256(
                source["indices"].tobytes()).hexdigest(),
            "global_directions_per_center": config["global_directions_per_center"][system],
            "source_hashes": source_hashes,
        }
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V50 {system} output exists: {output}")
    output.mkdir(parents=True)
    centers, states = source["centers"], source["states"]
    q_scale, z_scale = source["q_scale"], source["z_scale"]
    n, dimension = centers.shape
    physics = make_system(system)
    center_residual = np.asarray([
        np.linalg.norm(physics.residual(state, q)) /
        math.sqrt(physics.state_dimension)
        for state, q in zip(states, centers)])
    if center_residual.max() > 1e-8:
        raise ValueError(f"V50 {system} source physical states invalid")
    rng = np.random.default_rng(config["global_direction_seed_by_system"][system])
    direction_count = config["global_directions_per_center"][system]
    directions = rng.normal(size=(n, direction_count, dimension))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    global_hutch = np.random.default_rng(
        config["global_hutch_seed_by_system"][system]).choice(
            [-1., 1.], size=(n, config["global_hutchinson_probes_per_center"][system], dimension))
    global_raw, global_valid, global_wall = response_bank(
        system, centers, states, q_scale, z_scale, directions, global_hutch,
        config["scale"], config["workers"], config["chunk_size"])
    global_center_valid = global_valid.all(axis=1)
    if global_center_valid.sum() < 32:
        raise ValueError("V50 global response bank too incomplete to assess")
    scores = global_raw[global_center_valid].mean(axis=-1)
    valid_directions = directions[global_center_valid]
    with threadpool_limits(limits=1):
        moment = np.einsum("nk,nki,nkj->ij", scores, valid_directions,
                           valid_directions) / len(scores)
        projected, eigenvalues, _ = project_response_operator(moment)
        projector, rank, _ = extract_dominant_response_subspace(
            projected, mass=config["rank_mass_rule"])
        center_halves = [np.flatnonzero(global_center_valid & (np.arange(n) < n // 2)),
                         np.flatnonzero(global_center_valid & (np.arange(n) >= n // 2))]
        half_vectors = []
        for part in center_halves:
            half_moment = np.einsum(
                "nk,nki,nkj->ij", global_raw[part].mean(axis=-1),
                directions[part], directions[part]) / len(part)
            half_vectors.append(project_response_operator(half_moment)[2][:, :rank])
        q_sub = float(np.linalg.norm(half_vectors[0].T @ half_vectors[1]) ** 2 / rank)
    raw_operator = ((dimension + 2) * moment / np.trace(moment) - np.eye(dimension)) / 2
    e_proj = float(np.linalg.norm(projected - raw_operator) /
                   (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps))
    eigengap = float((eigenvalues[rank - 1] - eigenvalues[rank]) /
                     (eigenvalues[0] + 100 * np.finfo(float).eps))
    global_path = output / "global_bank.npz"
    np.savez_compressed(
        global_path, center_indices=source["indices"], centers=centers,
        states=states, directions=directions, hutchinson=global_hutch,
        raw_scores=global_raw, valid=global_valid,
        center_physical_residuals=center_residual)
    latent = np.random.default_rng(
        config["allocation_direction_seed_by_system"][system]).normal(
            size=(n, 8, dimension))
    local_directions = np.empty_like(latent)
    for sl, operator in ((slice(0, 4), projector),
                         (slice(4, 8), np.eye(dimension) - projector)):
        local_directions[:, sl] = latent[:, sl] @ operator.T
    local_directions /= np.linalg.norm(local_directions, axis=-1, keepdims=True)
    local_hutch = np.random.default_rng(
        config["allocation_hutch_seed_by_system"][system]).choice(
            [-1., 1.], size=(n, config["allocation_hutchinson_probes_per_center"], dimension))
    local_raw, local_valid, local_wall = response_bank(
        system, centers, states, q_scale, z_scale,
        local_directions, local_hutch, config["scale"],
        config["workers"], config["chunk_size"])
    local_center_valid = local_valid.all(axis=1)
    if local_center_valid.sum() < 32:
        raise ValueError("V50 local response bank too incomplete to assess")
    raw_valid = local_raw[local_center_valid]
    half = raw_valid.shape[-1] // 2
    total_a = dimension * raw_valid[:, :, :half].mean(axis=(1, 2))
    total_b = dimension * raw_valid[:, :, half:].mean(axis=(1, 2))
    normalizer = float(np.mean(np.r_[total_a, total_b]))
    rho_a = total_a / (total_a + normalizer)
    rho_b = total_b / (total_b + normalizer)
    def split_allocation(probes: slice) -> np.ndarray:
        tr = rank * raw_valid[:, :4, probes].mean(axis=(1, 2))
        tc = (dimension - rank) * raw_valid[:, 4:, probes].mean(axis=(1, 2))
        pair = np.stack((tr, tc), axis=1)
        return pair / pair.sum(axis=1, keepdims=True)
    pi_a, pi_b = split_allocation(slice(0, half)), split_allocation(slice(half, None))
    local_path = output / "allocation_bank.npz"
    np.savez_compressed(
        local_path, center_indices=source["indices"],
        directions=local_directions, hutchinson=local_hutch,
        raw_scores=local_raw, valid=local_valid)
    values = {
        "E_proj": e_proj, "Q_sub": q_sub,
        "Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
        "Q_alloc": float(np.mean(np.sqrt(pi_a * pi_b).sum(axis=1))),
        "S_rho": signal_ratio(rho_a, rho_b),
        "S_pi": signal_ratio(pi_a[:, 0], pi_b[:, 0]),
        "f_moment": float(global_center_valid.mean()),
        "f_alloc": float(local_center_valid.mean()),
        "g_R": eigengap,
        "E_sym": float(np.linalg.norm(projector - projector.T)),
        "E_idem": float(np.linalg.norm(projector @ projector - projector)),
        "E_trace": float(abs(np.trace(projector) - rank)),
    }
    threshold = config["thresholds"]
    passes = {
        "E_proj": e_proj <= threshold["E_proj_max"],
        "Q_sub": q_sub >= threshold["Q_sub_min"],
        "Q_int": values["Q_int"] >= threshold["Q_int_min"],
        "Q_alloc": values["Q_alloc"] >= threshold["Q_alloc_min"],
        "S_rho": values["S_rho"] >= threshold["S_rho_min"],
        "S_pi": values["S_pi"] >= threshold["S_pi_min"],
        "f_moment": values["f_moment"] >= threshold["coverage_min"],
        "f_alloc": values["f_alloc"] >= threshold["coverage_min"],
        "g_R": eigengap >= threshold["eigengap_min"],
        "E_sym": values["E_sym"] <= threshold["projector_error_max"],
        "E_idem": values["E_idem"] <= threshold["projector_error_max"],
        "E_trace": values["E_trace"] <= threshold["projector_error_max"],
    }
    result = {
        "status": "LRKZ_V50_REVISED_NUMERIC_GATE_PASS" if all(passes.values())
                  else "LRKZ_V50_REVISED_NUMERIC_GATE_FAIL",
        "system": system, "protocol_id": config["protocol_id"],
        "rank": rank, "center_count": n, "scale": config["scale"],
        "global_directions_per_center": direction_count,
        "global_hutchinson_probes_per_center": global_hutch.shape[1],
        "allocation_hutchinson_probes_per_center": local_hutch.shape[1],
        "values": values, "passes": passes, "thresholds": threshold,
        "all_numeric_pass": all(passes.values()),
        "max_center_physical_residual": float(center_residual.max()),
        "global_wall_sec": global_wall, "allocation_wall_sec": local_wall,
        "train_centers_only": True, "disjoint_from_previous_banks": True,
        "supervised_validation_or_test_inputs_used": False,
        "gate_result_used_to_select_scale_or_rank": False,
        "model_training_or_test_selection": False,
        "original_appendix_j_certified": False,
        "projector": projector.tolist(),
        "source_hashes": {**source_hashes, "global_bank": sha(global_path),
                          "allocation_bank": sha(local_path)},
        "claim_boundary": "Fresh train-only revised numeric gate under fixed resource-aware direction/probe budgets and unchanged numeric thresholds. This cannot retroactively certify the submitted Appendix J bank or end-to-end GANR supervision.",
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", choices=SYSTEMS, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    result = run(args.workspace.resolve(), args.root.resolve(),
                 args.config.resolve(), args.out.resolve(),
                 args.system, args.dry_run)
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "center_count",
                       "global_directions_per_center")
                      if key in result} | ({"rank": result["rank"],
                                            "values": result["values"],
                                            "passes": result["passes"]}
                                           if not args.dry_run else {}), indent=2))


if __name__ == "__main__":
    main()
