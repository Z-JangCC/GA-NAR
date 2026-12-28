"""Independent replay of the fresh V21 high-direction IEEE gate bank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator
from ganar.protocol.rng import scientific_rng
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.verify_abok_v19_ieee_independent_gate import signal


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root: Path, config_path: Path, runs: Path, output: Path) -> dict:
    root, config_path, runs, output = (path.resolve() for path in
                                           (root, config_path, runs, output))
    config = json.loads(config_path.read_text())
    summary_path = runs / "summary.json"
    summary = json.loads(summary_path.read_text())
    dataset_path = root / config["dataset"]
    global_path, local_path = runs / "global_bank.npz", runs / "allocation_bank.npz"
    if (summary["protocol_id"] != config["protocol_id"] or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["dataset"] != sha(dataset_path) or
            summary["source_hashes"]["global_bank"] != sha(global_path) or
            summary["source_hashes"]["allocation_bank"] != sha(local_path) or
            summary["test_used_for_selection"] or summary["original_appendix_j_certified"]):
        raise ValueError("V21 provenance mismatch")
    with np.load(dataset_path, allow_pickle=False) as ds:
        q, z, train, val, test = (ds[name] for name in
                                  ("q", "z", "train", "val", "test"))
        q_scale, z_scale = ds["q_scale"], ds["z_scale"]
        retained, removed = (ds[name].astype(int) for name in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = ds["fixed_output_values"]
    with np.load(global_path, allow_pickle=False) as bank:
        indices, centers, states = (bank[name] for name in
                                    ("center_indices", "centers", "states"))
        dirs, hutch, raw, valid = (bank[name] for name in
                                   ("directions", "hutchinson", "raw_scores", "valid"))
    with np.load(local_path, allow_pickle=False) as bank:
        local_indices, local_dirs, local_hutch, local_raw, local_valid = (
            bank[name] for name in ("center_indices", "directions", "hutchinson",
                                   "raw_scores", "valid"))
    excluded = set()
    for relative in config["excluded_response_banks"]:
        with np.load(root / relative, allow_pickle=False) as bank:
            excluded.update(bank["center_indices"].astype(int).tolist())
    n, _, d = dirs.shape
    if (n != 1024 or dirs.shape != (1024, 1024, 99) or raw.shape != (1024, 1024, 8) or
            local_raw.shape != (1024, 8, 1024) or
            not np.array_equal(indices, local_indices) or
            len(np.unique(indices)) != n or not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            set(indices.tolist()) & excluded or
            not np.array_equal(centers, q[indices]) or
            not np.array_equal(states[:, retained], z[indices]) or
            not np.allclose(states[:, removed], fixed, rtol=0, atol=1e-12) or
            not valid.all() or not local_valid.all() or
            not np.isfinite(raw).all() or not np.isfinite(local_raw).all()):
        raise ValueError("V21 bank shape, split or center contract failed")
    expected_dirs = scientific_rng("sphere_direction", config["global_direction_namespace"]).normal(
        size=dirs.shape)
    expected_dirs /= np.linalg.norm(expected_dirs, axis=-1, keepdims=True)
    expected_hutch = np.random.default_rng(config["global_hutch_seed"]).choice(
        [-1., 1.], size=hutch.shape)
    expected_local_hutch = np.random.default_rng(config["allocation_hutch_seed"]).choice(
        [-1., 1.], size=local_hutch.shape)
    if (not np.array_equal(dirs, expected_dirs) or
            not np.array_equal(hutch, expected_hutch) or
            not np.array_equal(local_hutch, expected_local_hutch)):
        raise ValueError("V21 direction or Hutchinson RNG differs")
    with threadpool_limits(limits=1):
        physical, ok = response_scores_v2(
            make_system("ieee118_acpf"), states[0], centers[0], q_scale,
            z_scale, retained, dirs[0, 0], config["scale"], hutch[0])
    spot_error = float(np.max(np.abs(physical - raw[0, 0]))) if ok else float("inf")
    if spot_error > 1e-10:
        raise ValueError("V21 physical response spot replay failed")
    scores = raw.mean(axis=-1)
    with threadpool_limits(limits=1):
        moment = np.einsum("nk,nki,nkj->ij", scores, dirs, dirs) / n
        projected, eigenvalues, _ = project_response_operator(moment)
        projector, rank, _ = extract_dominant_response_subspace(
            projected, mass=config["rank_mass_rule"])
        half_vectors = []
        for part in (slice(0, n // 2), slice(n // 2, n)):
            half_moment = np.einsum("nk,nki,nkj->ij", scores[part],
                                    dirs[part], dirs[part]) / (n // 2)
            half_vectors.append(project_response_operator(half_moment)[2][:, :rank])
        q_sub = float(np.linalg.norm(half_vectors[0].T @ half_vectors[1]) ** 2 / rank)
    expected_local_dirs = scientific_rng("allocation_latent", config["allocation_direction_namespace"]).normal(
        size=local_dirs.shape)
    for sl, operator in ((slice(0, 4), projector),
                         (slice(4, 8), np.eye(d) - projector)):
        expected_local_dirs[:, sl] = expected_local_dirs[:, sl] @ operator.T
    expected_local_dirs /= np.linalg.norm(expected_local_dirs, axis=-1, keepdims=True)
    if not np.allclose(local_dirs, expected_local_dirs, rtol=0, atol=1e-12):
        raise ValueError("V21 allocation directions differ from projector")
    raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
    half = local_raw.shape[-1] // 2
    total_a = d * local_raw[:, :, :half].mean(axis=(1, 2))
    total_b = d * local_raw[:, :, half:].mean(axis=(1, 2))
    normalizer = float(np.mean(np.r_[total_a, total_b]))
    rho_a, rho_b = total_a / (total_a + normalizer), total_b / (total_b + normalizer)
    allocations = []
    for sl in (slice(0, half), slice(half, None)):
        tr = rank * local_raw[:, :4, sl].mean(axis=(1, 2))
        tc = (d - rank) * local_raw[:, 4:, sl].mean(axis=(1, 2))
        pair = np.stack((tr, tc), axis=1)
        allocations.append(pair / pair.sum(axis=1, keepdims=True))
    pa, pb = allocations
    values = {"E_proj": float(np.linalg.norm(projected - raw_operator) /
                                      (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps)),
              "Q_sub": q_sub, "Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
              "Q_alloc": float(np.mean(np.sqrt(pa * pb).sum(axis=1))),
              "S_rho": signal(rho_a, rho_b), "S_pi": signal(pa[:, 0], pb[:, 0]),
              "f_moment": float(valid.all(axis=1).mean()),
              "f_alloc": float(local_valid.all(axis=1).mean()),
              "g_R": float((eigenvalues[rank - 1] - eigenvalues[rank]) /
                           (eigenvalues[0] + 100 * np.finfo(float).eps)),
              "E_sym": float(np.linalg.norm(projector - projector.T)),
              "E_idem": float(np.linalg.norm(projector @ projector - projector)),
              "E_trace": float(abs(np.trace(projector) - rank))}
    if (rank != summary["rank"] or any(not np.isclose(v, summary["values"][k],
                                                       rtol=0, atol=1e-9)
                                        for k, v in values.items())):
        raise ValueError("V21 saved gate values do not replay")
    threshold = config["thresholds"]
    passed = {"E_proj": values["E_proj"] <= threshold["E_proj_max"],
              "Q_sub": values["Q_sub"] >= threshold["Q_sub_min"],
              "Q_int": values["Q_int"] >= threshold["Q_int_min"],
              "Q_alloc": values["Q_alloc"] >= threshold["Q_alloc_min"],
              "S_rho": values["S_rho"] >= threshold["S_rho_min"],
              "S_pi": values["S_pi"] >= threshold["S_pi_min"],
              "f_moment": values["f_moment"] >= threshold["coverage_min"],
              "f_alloc": values["f_alloc"] >= threshold["coverage_min"],
              "g_R": values["g_R"] >= threshold["eigengap_min"],
              "E_sym": values["E_sym"] <= threshold["projector_error_max"],
              "E_idem": values["E_idem"] <= threshold["projector_error_max"],
              "E_trace": values["E_trace"] <= threshold["projector_error_max"]}
    if passed != summary["passes"] or all(passed.values()) != summary["all_numeric_pass"]:
        raise ValueError("V21 saved gate status differs")
    report = {"status": "PASS_V21_INDEPENDENT_PHYSICAL_GATE_REPLAY",
              "numeric_gate_pass": summary["all_numeric_pass"],
              "rank": rank, "values": values,
              "physical_spot_max_abs_error": spot_error,
              "center_overlap_with_previous_banks": 0,
              "test_used_for_selection": False,
              "original_appendix_j_certified": False,
              "source_sha256": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "summary": sha(summary_path), "global_bank": sha(global_path),
                                "allocation_bank": sha(local_path), "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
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
