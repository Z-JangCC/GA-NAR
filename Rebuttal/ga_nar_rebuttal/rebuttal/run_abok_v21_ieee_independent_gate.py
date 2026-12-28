"""Fresh disjoint-bank replication of the high-direction revised IEEE gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator
from ganar.protocol.rng import scientific_rng
from rebuttal.run_abok_v19_ieee_independent_gate import response_bank, signal_ratio


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(root: Path, config_path: Path, out: Path, dry_run: bool) -> dict:
    root, config_path, out = root.resolve(), config_path.resolve(), out.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_V21_IEEE_INDEPENDENT_HIGH_DIRECTION_GATE" or
            config["center_count"] != 1024 or config["global_directions_per_center"] != 1024 or
            config["global_hutchinson_probes_per_center"] != 8 or
            config["allocation_directions_per_subspace"] != 4 or
            config["allocation_hutchinson_probes_per_center"] != 1024 or
            config["rank_mass_rule"] != .8 or config["scale"] != .02 or
            config["test_used_for_selection"] or config["original_appendix_j_certified"]):
        raise ValueError("V21 locked revised protocol differs")
    dataset_path = root / config["dataset"]
    excluded_paths = [root / relative for relative in config["excluded_response_banks"]]
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained, removed = (data[name].astype(int) for name in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
        train, val, test = (data[name].astype(int) for name in ("train", "val", "test"))
    excluded = set()
    for path in excluded_paths:
        with np.load(path, allow_pickle=False) as bank:
            excluded.update(bank["center_indices"].astype(int).tolist())
    eligible = np.asarray(sorted(set(train.tolist()) - excluded), dtype=int)
    indices = np.random.default_rng(config["center_seed"]).choice(
        eligible, config["center_count"], replace=False)
    if (len(np.unique(indices)) != len(indices) or
            set(indices.tolist()) & excluded or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size):
        raise ValueError("V21 bank is not disjoint/train-only")
    source = {"config": sha(config_path), "dataset": sha(dataset_path),
              "physical_worker": sha(Path(response_bank.__code__.co_filename)),
              "code": sha(Path(__file__))}
    source.update({f"excluded_{i}": sha(path) for i, path in enumerate(excluded_paths)})
    if dry_run:
        return {"status": "V21_DRY_RUN", "center_count": len(indices),
                "eligible_count": len(eligible), "excluded_count": len(excluded),
                "center_indices_sha256": hashlib.sha256(indices.tobytes()).hexdigest(),
                "physical_response_calls": len(indices) * (config["global_directions_per_center"] + 8),
                "source_sha256": source}
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    n, d = len(indices), q.shape[1]
    centers = q[indices]
    states = np.empty((n, len(retained) + len(removed)))
    states[:, retained] = z[indices]
    states[:, removed] = fixed
    directions = scientific_rng("sphere_direction", config["global_direction_namespace"]).normal(
        size=(n, config["global_directions_per_center"], d))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    global_hutch = np.random.default_rng(config["global_hutch_seed"]).choice(
        [-1., 1.], size=(n, config["global_hutchinson_probes_per_center"], d))
    global_raw, global_valid, global_wall = response_bank(
        centers, states, q_scale, z_scale, retained, directions,
        global_hutch, config["scale"], config["workers"], config["chunk_size"])
    if not global_valid.all() or not np.isfinite(global_raw).all():
        raise ValueError("V21 global physical responses incomplete")
    global_path = out / "global_bank.npz"
    np.savez_compressed(global_path, center_indices=indices, centers=centers,
                        states=states, directions=directions, hutchinson=global_hutch,
                        raw_scores=global_raw, valid=global_valid)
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
        raise ValueError("V21 local physical responses incomplete")
    local_path = out / "allocation_bank.npz"
    np.savez_compressed(local_path, center_indices=indices,
                        directions=allocation_directions, hutchinson=allocation_hutch,
                        raw_scores=allocation_raw, valid=allocation_valid)
    half = allocation_raw.shape[-1] // 2
    total_a = d * allocation_raw[:, :, :half].mean(axis=(1, 2))
    total_b = d * allocation_raw[:, :, half:].mean(axis=(1, 2))
    normalizer = float(np.mean(np.r_[total_a, total_b]))
    rho_a = total_a / (total_a + normalizer)
    rho_b = total_b / (total_b + normalizer)
    def split_allocation(probes):
        tr = rank * allocation_raw[:, :4, probes].mean(axis=(1, 2))
        tc = (d - rank) * allocation_raw[:, 4:, probes].mean(axis=(1, 2))
        pair = np.stack((tr, tc), axis=1)
        return pair / pair.sum(axis=1, keepdims=True)
    pi_a, pi_b = split_allocation(slice(0, half)), split_allocation(slice(half, None))
    values = {"E_proj": e_proj, "Q_sub": q_sub,
              "Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
              "Q_alloc": float(np.mean(np.sqrt(pi_a * pi_b).sum(axis=1))),
              "S_rho": signal_ratio(rho_a, rho_b),
              "S_pi": signal_ratio(pi_a[:, 0], pi_b[:, 0]),
              "f_moment": float(global_valid.all(axis=1).mean()),
              "f_alloc": float(allocation_valid.all(axis=1).mean()),
              "g_R": eigengap,
              "E_sym": float(np.linalg.norm(projector - projector.T)),
              "E_idem": float(np.linalg.norm(projector @ projector - projector)),
              "E_trace": float(abs(np.trace(projector) - rank))}
    threshold = config["thresholds"]
    passes = {"E_proj": e_proj <= threshold["E_proj_max"],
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
              "E_trace": values["E_trace"] <= threshold["projector_error_max"]}
    report = {"status": "V21_REVISED_GATE_PASS" if all(passes.values()) else "V21_REVISED_GATE_FAIL",
              "protocol_id": config["protocol_id"], "rank_mass_rule": config["rank_mass_rule"],
              "rank": rank, "center_count": n, "train_only": True,
              "disjoint_from_previous_banks": True,
              "test_used_for_selection": False,
              "original_appendix_j_certified": False,
              "pilot_derived_revised_protocol": True,
              "all_numeric_pass": all(passes.values()), "values": values,
              "passes": passes, "thresholds": threshold,
              "global_wall_sec": global_wall, "allocation_wall_sec": allocation_wall,
              "source_hashes": {**source, "global_bank": sha(global_path),
                                "allocation_bank": sha(local_path)},
              "scope": config["scope"]}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = run(args.root, args.config, args.out, args.dry_run)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
