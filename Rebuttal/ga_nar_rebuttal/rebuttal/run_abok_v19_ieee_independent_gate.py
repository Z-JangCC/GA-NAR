"""Fresh independent train-only check of the pilot-derived revised IEEE gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator
from ganar.protocol.rng import scientific_rng
from rebuttal.run_e04j_direction_budget_pilot import chunk


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def signal_ratio(first: np.ndarray, second: np.ndarray) -> float:
    disagreement = float(np.mean((first - second) ** 2))
    signal = max(float(np.var((first + second) / 2)) - disagreement / 2, 0.0)
    return float(np.sqrt(signal / (disagreement / 2 + 100 * np.finfo(float).eps)))


def response_bank(centers, states, q_scale, z_scale, retained, directions,
                  hutchinson, scale, workers, chunk_size):
    raw = np.full((len(centers), directions.shape[1], hutchinson.shape[1]), np.nan)
    valid = np.zeros((len(centers), directions.shape[1]), dtype=bool)
    tasks = [(start, centers[start:start + chunk_size], states[start:start + chunk_size],
              q_scale, z_scale, retained, directions[start:start + chunk_size],
              hutchinson[start:start + chunk_size], scale)
             for start in range(0, len(centers), chunk_size)]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, values, okay = future.result()
            raw[start:start + len(values)] = values
            valid[start:start + len(values)] = okay
    return raw, valid, time.perf_counter() - started


def main_run(root: Path, config_path: Path, out: Path, dry_run: bool):
    root, config_path, out = root.resolve(), config_path.resolve(), out.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_V19_IEEE_INDEPENDENT_REVISED_GATE" or
            config["center_count"] != 1024 or config["global_directions_per_center"] != 256 or
            config["global_hutchinson_probes_per_center"] != 8 or
            config["allocation_directions_per_subspace"] != 4 or
            config["allocation_hutchinson_probes_per_center"] != 1024 or
            config["rank_mass_rule"] != .8 or config["scale"] != .02 or
            config["test_used_for_selection"] or config["original_appendix_j_certified"]):
        raise ValueError("V19 locked protocol differs")
    dataset_path = root / config["dataset"]
    excluded_paths = [root / path for path in config["excluded_response_banks"]]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        train, val, test = (dataset[name].astype(int) for name in ("train", "val", "test"))
        q, z_reduced = dataset["q"], dataset["z"]
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained, removed = (dataset[name].astype(int) for name in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = dataset["fixed_output_values"]
    excluded = set()
    for path in excluded_paths:
        with np.load(path, allow_pickle=False) as bank:
            excluded.update(bank["center_indices"].astype(int).tolist())
    eligible = np.asarray(sorted(set(train.tolist()) - excluded), dtype=int)
    indices = np.random.default_rng(config["center_seed"]).choice(
        eligible, config["center_count"], replace=False)
    if (len(np.unique(indices)) != config["center_count"] or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            set(indices.tolist()) & excluded):
        raise ValueError("V19 centers are not independent train-only centers")
    source_hashes = {"config": sha(config_path), "dataset": sha(dataset_path),
                     "global_worker": sha(Path(chunk.__code__.co_filename)),
                     "code": sha(Path(__file__))}
    source_hashes.update({f"excluded_{i}": sha(path) for i, path in enumerate(excluded_paths)})
    if dry_run:
        return {"status": "V19_DRY_RUN", "center_count": len(indices),
                "eligible_count": len(eligible), "excluded_count": len(excluded),
                "center_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
                "source_hashes": source_hashes,
                "estimated_response_calls": len(indices) * (config["global_directions_per_center"] + 2 * config["allocation_directions_per_subspace"])}
    if out.exists():
        raise FileExistsError(f"V19 output exists: {out}")
    out.mkdir(parents=True)
    centers = q[indices]
    states = np.empty((len(indices), len(retained) + len(removed)))
    states[:, retained] = z_reduced[indices]
    states[:, removed] = fixed
    n, d = len(centers), centers.shape[1]
    directions = scientific_rng("sphere_direction", config["global_direction_namespace"]).normal(
        size=(n, config["global_directions_per_center"], d))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    global_hutch = np.random.default_rng(config["global_hutch_seed"]).choice(
        [-1., 1.], size=(n, config["global_hutchinson_probes_per_center"], d))
    global_raw, global_valid, global_wall = response_bank(
        centers, states, q_scale, z_scale, retained, directions, global_hutch,
        config["scale"], config["workers"], config["chunk_size"])
    if not global_valid.all() or not np.isfinite(global_raw).all():
        raise ValueError("V19 global responses incomplete")
    np.savez_compressed(out / "global_bank.npz", center_indices=indices,
                        centers=centers, states=states, directions=directions,
                        hutchinson=global_hutch, raw_scores=global_raw, valid=global_valid)
    scores = global_raw.mean(axis=-1)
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
        q_sub = float(np.linalg.norm(half_vectors[0].T @ half_vectors[1]) ** 2 / rank)
    raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
    e_proj = float(np.linalg.norm(projected - raw_operator) /
                   (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps))
    eigengap = float((eigenvalues[rank - 1] - eigenvalues[rank]) /
                     (eigenvalues[0] + 100 * np.finfo(float).eps))
    latent = scientific_rng("allocation_latent", config["allocation_direction_namespace"]).normal(
        size=(n, 8, d))
    allocation_directions = np.empty_like(latent)
    for sl, operator in ((slice(0, 4), projector),
                         (slice(4, 8), np.eye(d) - projector)):
        allocation_directions[:, sl] = latent[:, sl] @ operator.T
    allocation_directions /= np.linalg.norm(allocation_directions, axis=-1, keepdims=True)
    allocation_hutch = np.random.default_rng(config["allocation_hutch_seed"]).choice(
        [-1., 1.], size=(n, config["allocation_hutchinson_probes_per_center"], d))
    allocation_raw, allocation_valid, allocation_wall = response_bank(
        centers, states, q_scale, z_scale, retained,
        allocation_directions, allocation_hutch, config["scale"],
        config["workers"], config["chunk_size"])
    if not allocation_valid.all() or not np.isfinite(allocation_raw).all():
        raise ValueError("V19 allocation responses incomplete")
    np.savez_compressed(out / "allocation_bank.npz", center_indices=indices,
                        directions=allocation_directions, hutchinson=allocation_hutch,
                        raw_scores=allocation_raw, valid=allocation_valid)
    half = allocation_raw.shape[-1] // 2
    rho_raw_a = d * allocation_raw[:, :, :half].mean(axis=(1, 2))
    rho_raw_b = d * allocation_raw[:, :, half:].mean(axis=(1, 2))
    rho_normalizer = float(np.mean(np.r_[rho_raw_a, rho_raw_b]))
    rho_a = rho_raw_a / (rho_raw_a + rho_normalizer)
    rho_b = rho_raw_b / (rho_raw_b + rho_normalizer)
    def allocation_part(probe_slice):
        tr = rank * allocation_raw[:, :4, probe_slice].mean(axis=(1, 2))
        tc = (d - rank) * allocation_raw[:, 4:, probe_slice].mean(axis=(1, 2))
        return np.stack((tr, tc), axis=1)
    a, b = allocation_part(slice(0, half)), allocation_part(slice(half, None))
    pi_a, pi_b = a / a.sum(axis=1, keepdims=True), b / b.sum(axis=1, keepdims=True)
    q_alloc = float(np.mean(np.sqrt(pi_a * pi_b).sum(axis=1)))
    values = {"E_proj": e_proj, "Q_sub": q_sub,
              "Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
              "Q_alloc": q_alloc, "S_rho": signal_ratio(rho_a, rho_b),
              "S_pi": signal_ratio(pi_a[:, 0], pi_b[:, 0]),
              "f_moment": float(global_valid.all(axis=1).mean()),
              "f_alloc": float(allocation_valid.all(axis=1).mean()),
              "g_R": eigengap,
              "E_sym": float(np.linalg.norm(projector - projector.T)),
              "E_idem": float(np.linalg.norm(projector @ projector - projector)),
              "E_trace": float(abs(np.trace(projector) - rank))}
    thresholds = config["thresholds"]
    passes = {"E_proj": e_proj <= thresholds["E_proj_max"],
              "Q_sub": q_sub >= thresholds["Q_sub_min"],
              "Q_int": values["Q_int"] >= thresholds["Q_int_min"],
              "Q_alloc": q_alloc >= thresholds["Q_alloc_min"],
              "S_rho": values["S_rho"] >= thresholds["S_rho_min"],
              "S_pi": values["S_pi"] >= thresholds["S_pi_min"],
              "f_moment": values["f_moment"] >= thresholds["coverage_min"],
              "f_alloc": values["f_alloc"] >= thresholds["coverage_min"],
              "g_R": eigengap >= thresholds["eigengap_min"],
              "E_sym": values["E_sym"] <= thresholds["projector_error_max"],
              "E_idem": values["E_idem"] <= thresholds["projector_error_max"],
              "E_trace": values["E_trace"] <= thresholds["projector_error_max"]}
    report = {"status": "V19_REVISED_GATE_PASS" if all(passes.values()) else "V19_REVISED_GATE_FAIL",
              "protocol_id": config["protocol_id"], "rank_mass_rule": config["rank_mass_rule"],
              "rank": rank, "center_count": n, "train_only": True,
              "disjoint_from_previous_banks": True, "test_used_for_selection": False,
              "original_appendix_j_certified": False, "pilot_derived_revised_protocol": True,
              "all_numeric_pass": all(passes.values()), "values": values, "passes": passes,
              "thresholds": thresholds,
              "global_wall_sec": global_wall, "allocation_wall_sec": allocation_wall,
              "source_hashes": {**source_hashes, "global_bank": sha(out / "global_bank.npz"),
                                "allocation_bank": sha(out / "allocation_bank.npz")},
              "scope": config["scope"]}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = main_run(args.root, args.config, args.out, args.dry_run)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
