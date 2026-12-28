"""Independently replay the saved V19 revised-gate response banks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def signal(first: np.ndarray, second: np.ndarray) -> float:
    disagreement = float(np.mean((first - second) ** 2))
    signal_var = max(float(np.var((first + second) / 2)) - disagreement / 2, 0.0)
    return float(np.sqrt(signal_var / (disagreement / 2 + 100 * np.finfo(float).eps)))


def verify(root: Path, config_path: Path, run_dir: Path, out: Path) -> dict:
    root, config_path, run_dir, out = (path.resolve() for path in
                                           (root, config_path, run_dir, out))
    config = json.loads(config_path.read_text())
    saved_path = run_dir / "summary.json"
    saved = json.loads(saved_path.read_text())
    if (saved["protocol_id"] != config["protocol_id"] or
            saved["source_hashes"]["config"] != sha(config_path) or
            saved["source_hashes"]["global_bank"] != sha(run_dir / "global_bank.npz") or
            saved["source_hashes"]["allocation_bank"] != sha(run_dir / "allocation_bank.npz") or
            saved["test_used_for_selection"] or saved["original_appendix_j_certified"]):
        raise ValueError("V19 summary provenance differs")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as ds:
        q, z, train, val, test = (ds[name] for name in ("q", "z", "train", "val", "test"))
        q_scale, z_scale = ds["q_scale"], ds["z_scale"]
        retained, removed = (ds[name].astype(int) for name in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = ds["fixed_output_values"]
    with np.load(run_dir / "global_bank.npz", allow_pickle=False) as bank:
        indices, centers, states = (bank[name] for name in
                                    ("center_indices", "centers", "states"))
        directions, hutch, raw, valid = (bank[name] for name in
                                         ("directions", "hutchinson", "raw_scores", "valid"))
    with np.load(run_dir / "allocation_bank.npz", allow_pickle=False) as bank:
        allocation_indices, allocation_directions, allocation_hutch = (
            bank[name] for name in ("center_indices", "directions", "hutchinson"))
        allocation_raw, allocation_valid = bank["raw_scores"], bank["valid"]
    excluded = set()
    for relative in config["excluded_response_banks"]:
        path = root / relative
        with np.load(path, allow_pickle=False) as bank:
            excluded.update(bank["center_indices"].astype(int).tolist())
    n, _, d = directions.shape
    if (n != config["center_count"] or raw.shape != (n, 256, 8) or
            allocation_raw.shape != (n, 8, 1024) or not valid.all() or
            not allocation_valid.all() or not np.isfinite(raw).all() or
            not np.isfinite(allocation_raw).all() or
            not np.array_equal(indices, allocation_indices) or
            len(set(indices.tolist())) != n or
            not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            set(indices.tolist()) & excluded or
            not np.array_equal(centers, q[indices]) or
            not np.array_equal(states[:, retained], z[indices]) or
            not np.allclose(states[:, removed], fixed, rtol=0, atol=1e-12)):
        raise ValueError("V19 train-only response-bank contract failed")
    with threadpool_limits(limits=1):
        spot, ok = response_scores_v2(
            make_system("ieee118_acpf"), states[0], centers[0], q_scale,
            z_scale, retained, directions[0, 0], config["scale"], hutch[0])
    spot_error = float(np.max(np.abs(spot - raw[0, 0]))) if ok else float("inf")
    if spot_error > 1e-10:
        raise ValueError("V19 physical response spot replay failed")
    scores = raw.mean(axis=-1)
    with threadpool_limits(limits=1):
        moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / n
        projected, eigenvalues, _ = project_response_operator(moment)
        projector, rank, _ = extract_dominant_response_subspace(
            projected, mass=config["rank_mass_rule"])
        half_vectors = []
        for part in (slice(0, n // 2), slice(n // 2, n)):
            half_moment = np.einsum("nk,nki,nkj->ij", scores[part],
                                    directions[part], directions[part]) / (n // 2)
            half_vectors.append(project_response_operator(half_moment)[2][:, :rank])
        overlap = float(np.linalg.norm(half_vectors[0].T @ half_vectors[1]) ** 2 / rank)
    raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
    half = allocation_raw.shape[-1] // 2
    total_a = d * allocation_raw[:, :, :half].mean(axis=(1, 2))
    total_b = d * allocation_raw[:, :, half:].mean(axis=(1, 2))
    normalizer = float(np.mean(np.r_[total_a, total_b]))
    rho_a, rho_b = total_a / (total_a + normalizer), total_b / (total_b + normalizer)
    allocations = []
    for part in (slice(0, half), slice(half, None)):
        tr = rank * allocation_raw[:, :4, part].mean(axis=(1, 2))
        tc = (d - rank) * allocation_raw[:, 4:, part].mean(axis=(1, 2))
        pair = np.stack((tr, tc), axis=1)
        allocations.append(pair / pair.sum(axis=1, keepdims=True))
    pi_a, pi_b = allocations
    values = {
        "E_proj": float(np.linalg.norm(projected - raw_operator) /
                        (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps)),
        "Q_sub": overlap,
        "Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
        "Q_alloc": float(np.mean(np.sqrt(pi_a * pi_b).sum(axis=1))),
        "S_rho": signal(rho_a, rho_b),
        "S_pi": signal(pi_a[:, 0], pi_b[:, 0]),
        "f_moment": float(valid.all(axis=1).mean()),
        "f_alloc": float(allocation_valid.all(axis=1).mean()),
        "g_R": float((eigenvalues[rank - 1] - eigenvalues[rank]) /
                      (eigenvalues[0] + 100 * np.finfo(float).eps)),
        "E_sym": float(np.linalg.norm(projector - projector.T)),
        "E_idem": float(np.linalg.norm(projector @ projector - projector)),
        "E_trace": float(abs(np.trace(projector) - rank)),
    }
    if (rank != saved["rank"] or any(not np.isclose(value, saved["values"][key],
                                                    rtol=0, atol=1e-9)
                                        for key, value in values.items())):
        raise ValueError("V19 gate values do not independently replay")
    thresholds = config["thresholds"]
    passes = {"E_proj": values["E_proj"] <= thresholds["E_proj_max"],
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
              "E_trace": values["E_trace"] <= thresholds["projector_error_max"]}
    if passes != saved["passes"] or all(passes.values()) != saved["all_numeric_pass"]:
        raise ValueError("V19 gate decisions do not replay")
    report = {"status": "PASS_V19_INDEPENDENT_GATE_REPLAY",
              "numeric_gate_pass": all(passes.values()), "rank": rank,
              "values": values, "passes": passes,
              "physical_spot_max_abs_error": spot_error,
              "center_overlap_with_previous_banks": 0,
              "test_used_for_selection": False, "original_appendix_j_certified": False,
              "source_sha256": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "summary": sha(saved_path),
                                "global_bank": sha(run_dir / "global_bank.npz"),
                                "allocation_bank": sha(run_dir / "allocation_bank.npz"),
                                "code": sha(Path(__file__))}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.config, args.runs, args.out)
    print(json.dumps({"status": report["status"], "numeric_gate_pass": report["numeric_gate_pass"],
                      "rank": report["rank"], "values": report["values"]}, indent=2))


if __name__ == "__main__":
    main()
