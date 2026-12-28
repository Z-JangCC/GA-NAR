"""Read-only replay of fixed Kuramoto/Heat revised numeric gate banks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.nrgd.dominant_subspace import (
    extract_dominant_response_subspace, project_response_operator)
from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system


SYSTEMS = ("kuramoto64", "nonlinear_heat_fem")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def signal_ratio(a: np.ndarray, b: np.ndarray) -> float:
    disagreement = float(np.mean((a - b) ** 2))
    signal = max(float(np.var((a + b) / 2)) - disagreement / 2, 0.0)
    return math.sqrt(signal / (disagreement / 2 + 100 * np.finfo(float).eps))


def verify_one(workspace: Path, root: Path, config_path: Path,
               config: dict, system: str) -> dict:
    folder = root / "rebuttal_runs/LRKZ_OTHER_SYSTEMS_GATE_V50" / system
    summary_path = folder / "summary.json"
    global_path = folder / "global_bank.npz"
    local_path = folder / "allocation_bank.npz"
    summary = json.loads(summary_path.read_text())
    if (summary["status"] not in ("LRKZ_V50_REVISED_NUMERIC_GATE_PASS",
                                  "LRKZ_V50_REVISED_NUMERIC_GATE_FAIL") or
            summary["system"] != system or summary["center_count"] != 512 or
            summary["protocol_id"] != config["protocol_id"] or
            summary["scale"] != .02 or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["global_bank"] != sha(global_path) or
            summary["source_hashes"]["allocation_bank"] != sha(local_path) or
            summary["supervised_validation_or_test_inputs_used"] or
            summary["gate_result_used_to_select_scale_or_rank"] or
            summary["model_training_or_test_selection"] or
            summary["original_appendix_j_certified"]):
        raise ValueError(f"V50 {system} summary source or scope invalid")
    release = workspace / config["source_release"] / "data_store"
    dataset_path = release / "processed" / system / "dataset.npz"
    archived_path = release / "geometry" / system / "geometry.npz"
    v21_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
    v26_path = root / "rebuttal_runs/LRKZ_GEOMETRY_EXPANSION_V26" / system / "targets.npz"
    expected_hashes = {
        "dataset": dataset_path, "archived_geometry": archived_path,
        "v21_targets": v21_path, "v26_targets": v26_path,
    }
    if any(summary["source_hashes"][key] != sha(path)
           for key, path in expected_hashes.items()):
        raise ValueError(f"V50 {system} old geometry source changed")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    old_rows = set()
    for path in (archived_path, v21_path, v26_path):
        with np.load(path, allow_pickle=False) as old:
            old_rows.update(row.tobytes() for row in np.ascontiguousarray(old["centers"]))
    with np.load(global_path, allow_pickle=False) as bank:
        ids, centers, states = (bank[key] for key in
                                ("center_indices", "centers", "states"))
        directions, hutch, raw, valid = (
            bank["directions"], bank["hutchinson"], bank["raw_scores"], bank["valid"])
        saved_center_residual = bank["center_physical_residuals"]
    with np.load(local_path, allow_pickle=False) as bank:
        local_ids, local_directions, local_hutch, local_raw, local_valid = (
            bank["center_indices"], bank["directions"], bank["hutchinson"],
            bank["raw_scores"], bank["valid"])
    n, dimension = centers.shape
    if (n != 512 or not np.array_equal(ids, local_ids) or
            not np.array_equal(centers, q[ids]) or
            not np.array_equal(states, z[ids]) or
            not np.isin(ids, train).all() or
            np.intersect1d(ids, val).size or np.intersect1d(ids, test).size or
            any(row.tobytes() in old_rows for row in np.ascontiguousarray(centers)) or
            raw.shape != (n, config["global_directions_per_center"][system],
                          config["global_hutchinson_probes_per_center"][system]) or
            local_raw.shape != (n, 8, 128) or
            valid.shape != raw.shape[:2] or local_valid.shape != local_raw.shape[:2] or
            not np.isfinite(raw[valid]).all() or
            not np.isfinite(local_raw[local_valid]).all()):
        raise ValueError(f"V50 {system} center or bank geometry invalid")
    physical = make_system(system)
    residual = np.asarray([
        np.linalg.norm(physical.residual(state, parameter)) /
        math.sqrt(physical.state_dimension)
        for state, parameter in zip(states, centers)])
    if not np.allclose(residual, saved_center_residual, rtol=0, atol=1e-10):
        raise ValueError(f"V50 {system} physical source residuals differ")
    center_valid = valid.all(axis=1)
    scores = raw[center_valid].mean(axis=-1)
    directions_valid = directions[center_valid]
    with threadpool_limits(limits=1):
        moment = np.einsum("nk,nki,nkj->ij", scores, directions_valid,
                           directions_valid) / len(scores)
        projected, eigenvalues, _ = project_response_operator(moment)
        projector, rank, _ = extract_dominant_response_subspace(
            projected, mass=config["rank_mass_rule"])
        half_vectors = []
        for part in (np.flatnonzero(center_valid & (np.arange(n) < n // 2)),
                     np.flatnonzero(center_valid & (np.arange(n) >= n // 2))):
            half_moment = np.einsum(
                "nk,nki,nkj->ij", raw[part].mean(axis=-1),
                directions[part], directions[part]) / len(part)
            half_vectors.append(project_response_operator(half_moment)[2][:, :rank])
        q_sub = float(np.linalg.norm(half_vectors[0].T @ half_vectors[1]) ** 2 / rank)
    raw_operator = ((dimension + 2) * moment / np.trace(moment) - np.eye(dimension)) / 2
    e_proj = float(np.linalg.norm(projected - raw_operator) /
                   (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps))
    eigengap = float((eigenvalues[rank - 1] - eigenvalues[rank]) /
                     (eigenvalues[0] + 100 * np.finfo(float).eps))
    allocation_valid = local_valid.all(axis=1)
    local = local_raw[allocation_valid]
    split = local.shape[-1] // 2
    total_a = dimension * local[:, :, :split].mean(axis=(1, 2))
    total_b = dimension * local[:, :, split:].mean(axis=(1, 2))
    normalizer = float(np.mean(np.r_[total_a, total_b]))
    rho_a = total_a / (total_a + normalizer)
    rho_b = total_b / (total_b + normalizer)
    def pi(part: slice) -> np.ndarray:
        a = rank * local[:, :4, part].mean(axis=(1, 2))
        b = (dimension - rank) * local[:, 4:, part].mean(axis=(1, 2))
        pair = np.stack((a, b), axis=1)
        return pair / pair.sum(axis=1, keepdims=True)
    pi_a, pi_b = pi(slice(0, split)), pi(slice(split, None))
    values = {
        "E_proj": e_proj, "Q_sub": q_sub,
        "Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
        "Q_alloc": float(np.mean(np.sqrt(pi_a * pi_b).sum(axis=1))),
        "S_rho": signal_ratio(rho_a, rho_b),
        "S_pi": signal_ratio(pi_a[:, 0], pi_b[:, 0]),
        "f_moment": float(center_valid.mean()),
        "f_alloc": float(allocation_valid.mean()),
        "g_R": eigengap,
        "E_sym": float(np.linalg.norm(projector - projector.T)),
        "E_idem": float(np.linalg.norm(projector @ projector - projector)),
        "E_trace": float(abs(np.trace(projector) - rank)),
    }
    if rank != summary["rank"]:
        raise ValueError(f"V50 {system} selected rank differs")
    for name, value in values.items():
        if abs(value - summary["values"][name]) > 1e-9:
            raise ValueError(f"V50 {system} metric {name} differs")
    if not np.allclose(projector, np.asarray(summary["projector"]), rtol=0, atol=1e-10):
        raise ValueError(f"V50 {system} projector differs")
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
        "g_R": values["g_R"] >= thresholds["eigengap_min"],
        "E_sym": values["E_sym"] <= thresholds["projector_error_max"],
        "E_idem": values["E_idem"] <= thresholds["projector_error_max"],
        "E_trace": values["E_trace"] <= thresholds["projector_error_max"],
    }
    if passes != summary["passes"] or all(passes.values()) != summary["all_numeric_pass"]:
        raise ValueError(f"V50 {system} gate pass flags differ")
    spots = 0
    max_spot_gap = 0.0
    for center_index in (0, n // 2, n - 1):
        for direction_index in (0, directions.shape[1] - 1):
            estimated, okay = estimate_standardized_response_scores(
                physical, states[center_index], centers[center_index],
                q_scale, z_scale, directions[center_index, direction_index],
                config["scale"], hutch[center_index])
            if not okay or not valid[center_index, direction_index]:
                raise ValueError("V50 global physical response spot invalid")
            gap = float(np.max(np.abs(estimated - raw[center_index, direction_index])))
            max_spot_gap = max(max_spot_gap, gap)
            spots += 1
        for direction_index in (0, 4):
            estimated, okay = estimate_standardized_response_scores(
                physical, states[center_index], centers[center_index],
                q_scale, z_scale, local_directions[center_index, direction_index],
                config["scale"], local_hutch[center_index])
            if not okay or not local_valid[center_index, direction_index]:
                raise ValueError("V50 local physical response spot invalid")
            gap = float(np.max(np.abs(estimated - local_raw[center_index, direction_index])))
            max_spot_gap = max(max_spot_gap, gap)
            spots += 1
    if max_spot_gap > 1e-10:
        raise ValueError(f"V50 {system} response spot gap {max_spot_gap}")
    return {
        "system": system, "status": summary["status"],
        "rank": rank, "all_numeric_pass": all(passes.values()),
        "values": values, "passes": passes,
        "physical_response_spots": spots,
        "max_spot_abs_error": max_spot_gap,
        "source_hashes": {"summary": sha(summary_path),
                          "global_bank": sha(global_path),
                          "allocation_bank": sha(local_path)},
    }


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_other_systems_gate_v50.json"
    config = json.loads(config_path.read_text())
    if (config["systems"] != list(SYSTEMS) or config["center_count"] != 512 or
            config["rank_mass_rule"] != .8 or config["scale"] != .02 or
            config["supervised_validation_or_test_inputs_used"] or
            config["gate_result_used_to_select_scale_or_rank"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V50 locked gate config changed")
    systems = {system: verify_one(workspace, root, config_path, config, system)
               for system in SYSTEMS}
    return {
        "status": "PASS_LRKZ_V50_TWO_SYSTEM_REVISED_GATE_BANK_REPLAYS",
        "systems": systems,
        "center_count_per_system": 512,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "verification_code": sha(Path(__file__))},
        "claim_boundary": "Two new revised train-only gate banks replay from saved response vectors and independent physical spots. Pass/fail outcomes apply only to this fixed revised protocol, not submitted Appendix J.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"],
                      "systems": {name: {"status": row["status"], "rank": row["rank"],
                                         "values": row["values"], "passes": row["passes"]}
                                  for name, row in result["systems"].items()}}, indent=2))


if __name__ == "__main__":
    main()
