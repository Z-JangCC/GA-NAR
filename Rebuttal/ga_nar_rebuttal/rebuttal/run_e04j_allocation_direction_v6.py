"""Extend rank-5 IEEE allocation scores to 64 directions on fixed train centers."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)
from ganar.protocol.rng import scientific_rng
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import signal_ratio


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def chunk(task):
    start, centers, states, q_scale, z_scale, retained, projector, latent_r, latent_c, hutch = task
    system = make_system("ieee118_acpf")
    complement = np.eye(projector.shape[0]) - projector
    raw_r = np.full((len(centers), 28, 64), np.nan)
    raw_c = np.full((len(centers), 28, 64), np.nan)
    for i, (q, state) in enumerate(zip(centers, states)):
        for latent, subspace, target in ((latent_r[i], projector, raw_r[i]),
                                         (latent_c[i], complement, raw_c[i])):
            directions = latent @ subspace.T
            norms = np.linalg.norm(directions, axis=1, keepdims=True)
            if np.any(norms <= 1e-12):
                raise ValueError("V6 degenerate projected latent direction")
            directions /= norms
            for j, direction in enumerate(directions):
                values, ok = response_scores_v2(system, state, q, q_scale,
                                                z_scale, retained, direction,
                                                0.02, hutch[i])
                if ok:
                    target[j] = values
    return start, raw_r, raw_c


def metrics(raw: np.ndarray, rank: int, direction_count: int) -> dict:
    per_subspace = direction_count // 2
    half = per_subspace // 2
    first_r = rank * raw[:, :half, :32].mean(axis=(1, 2))
    first_c = (99 - rank) * raw[:, 32:32 + half, :32].mean(axis=(1, 2))
    second_r = rank * raw[:, half:per_subspace, 32:].mean(axis=(1, 2))
    second_c = (99 - rank) * raw[:, 32 + half:32 + per_subspace, 32:].mean(axis=(1, 2))
    first = np.stack((first_r, first_c), axis=1)
    second = np.stack((second_r, second_c), axis=1)
    valid = (np.isfinite(first + second).all(axis=1) &
             (first.sum(axis=1) > 0) & (second.sum(axis=1) > 0))
    first = first[valid] / first[valid].sum(axis=1, keepdims=True)
    second = second[valid] / second[valid].sum(axis=1, keepdims=True)
    q_alloc = float(np.sqrt(first * second).sum(axis=1).mean())
    s_pi = signal_ratio(first[:, 0], second[:, 0])
    return {"allocation_directions_per_center": direction_count,
            "coverage": float(valid.mean()), "Q_alloc": q_alloc, "S_pi": s_pi,
            "pi_dominant_mean": float(np.mean((first[:, 0] + second[:, 0]) / 2)),
            "pi_dominant_std": float(np.std((first[:, 0] + second[:, 0]) / 2, ddof=1)),
            "Q_alloc_pass": q_alloc >= .90, "S_pi_pass": s_pi >= 2}


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_REVISED_RANK_ALLOCATION_DIRECTION_V6" or
            config["center_count"] != 256 or config["rank_mass_rule"] != .80 or
            config["existing_allocation_directions"] != 8 or
            config["new_dominant_latent_directions"] != 28 or
            config["new_complement_latent_directions"] != 28 or
            config["nested_allocation_direction_budgets"] != [8, 16, 32, 64] or
            config["hutchinson_probes_per_center"] != 64 or
            config["scale"] != .02 or config["workers"] != 32 or
            config["chunk_size"] != 8 or config["test_data_used"]):
        raise ValueError("V6 allocation-direction protocol changed")
    source_path = root / config["source_bank"]
    verification_path = root / config["source_verification"]
    projector_path = root / config["projector_bank"]
    dataset_path = root / config["dataset"]
    verified = json.loads(verification_path.read_text())
    if (verified["status"] != "PASS_E04J_IEEE_V5_ALLOCATION_RANK_COMPARISON_NOT_GATE" or
            verified["source_hashes"]["response_bank"] != sha(source_path) or
            verified["test_data_used"] or verified["full_appendix_j_certified"]):
        raise ValueError("V5 8-direction allocation bank is not verified")
    with np.load(source_path, allow_pickle=False) as source:
        old = source["raw_allocation"][1]
        indices, centers, hutch = (source[key] for key in
                                    ("center_indices", "centers", "hutchinson"))
        old_r, old_c = source["dominant_latent"], source["complement_latent"]
    with np.load(projector_path, allow_pickle=False) as geometry:
        states, scores, directions = (geometry[key] for key in
                                      ("states", "scores", "directions"))
        if (not np.array_equal(indices, geometry["center_indices"][:256]) or
                not np.array_equal(centers, geometry["centers"][:256])):
            raise ValueError("V6 centers differ from independent rank bank")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if not np.isin(indices, dataset["train"]).all():
            raise ValueError("V6 allocation centers are not train-only")
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / len(scores)
    projected, _, _ = project_response_operator(moment)
    projector, rank, _ = extract_dominant_response_subspace(projected, mass=.80)
    if rank != verified["rows"][1]["rank"]:
        raise ValueError("V6 revised rank differs from V5")
    new_r = scientific_rng("dominant_subspace_latent", config["dominant_latent_namespace"]).normal(
        size=(256, 28, 99))
    new_c = scientific_rng("complement_latent", config["complement_latent_namespace"]).normal(
        size=(256, 28, 99))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V6 allocation output exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    extra_r = np.full((256, 28, 64), np.nan)
    extra_c = np.full((256, 28, 64), np.nan)
    tasks = []
    for start in range(0, 256, config["chunk_size"]):
        stop = start + config["chunk_size"]
        tasks.append((start, centers[start:stop], states[start:stop], q_scale,
                      z_scale, retained, projector, new_r[start:stop],
                      new_c[start:stop], hutch[start:stop]))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, values_r, values_c = future.result()
            extra_r[start:start + len(values_r)] = values_r
            extra_c[start:start + len(values_c)] = values_c
            print(f"V6 allocation responses {start}:{start + len(values_r)}", flush=True)
    wall = time.perf_counter() - started
    raw = np.concatenate((np.concatenate((old[:, :4], extra_r), axis=1),
                          np.concatenate((old[:, 4:], extra_c), axis=1)), axis=1)
    if raw.shape != (256, 64, 64) or not np.isfinite(raw).all():
        raise ValueError("V6 physical allocation responses are incomplete")
    bank_out = output / "response_bank.npz"
    np.savez_compressed(bank_out, raw_allocation=raw, center_indices=indices,
                        centers=centers, hutchinson=hutch,
                        dominant_latent=np.concatenate((old_r, new_r), axis=1),
                        complement_latent=np.concatenate((old_c, new_c), axis=1),
                        projector=projector, rank=np.asarray(rank))
    rows = [metrics(raw, rank, count) for count in (8, 16, 32, 64)]
    if not np.isclose(rows[0]["Q_alloc"], verified["rows"][1]["Q_alloc"], rtol=0, atol=1e-10):
        raise ValueError("V6 8-direction prefix differs from V5")
    report = {"status": "E04J_IEEE_V6_ALLOCATION_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED",
              "center_count": 256, "rank_mass_rule": .80, "rank": rank,
              "hutchinson_probes_per_center": 64,
              "direction_budgets": [8, 16, 32, 64],
              "new_response_calls": 256 * 56,
              "wall_sec": wall, "rows": rows,
              "test_data_used": False, "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "v5_verification": sha(verification_path),
                                "v5_response_bank": sha(source_path),
                                "projector_bank": sha(projector_path),
                                "dataset": sha(dataset_path),
                                "response_bank": sha(bank_out),
                                "code": sha(Path(__file__))},
              "scope": "Nested 8/16/32/64 allocation-direction budget on fixed train centers, rank-5 revised projector and 64 independent Hutchinson probes. The original 8-direction prefix is reused. This is a revised-method diagnostic, not original Appendix J certification."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.config, args.out)
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
