"""Compare physical allocation signals under two frozen IEEE rank rules."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.data.geometry import build_geometry_banks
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
    start, centers, states, q_scale, z_scale, retained, projectors, latent_r, latent_c, hutch = task
    system = make_system("ieee118_acpf")
    raw = np.full((len(projectors), len(centers), 8, 64), np.nan)
    dimension = centers.shape[1]
    for k, projector in enumerate(projectors):
        complement = np.eye(dimension) - projector
        for i, (q, state) in enumerate(zip(centers, states)):
            directions = np.concatenate((latent_r[i] @ projector.T,
                                         latent_c[i] @ complement.T))
            norms = np.linalg.norm(directions, axis=-1, keepdims=True)
            if np.any(norms <= 1e-12):
                raise ValueError("degenerate allocation direction")
            directions /= norms
            for j, direction in enumerate(directions):
                values, ok = response_scores_v2(system, state, q, q_scale,
                                                z_scale, retained, direction,
                                                0.02, hutch[i])
                if ok:
                    raw[k, i, j] = values
    return start, raw


def allocation_metrics(raw: np.ndarray, rank: int, dimension: int) -> dict:
    first_r = rank * raw[:, 0:2, :32].mean(axis=(1, 2))
    first_c = (dimension - rank) * raw[:, 4:6, :32].mean(axis=(1, 2))
    second_r = rank * raw[:, 2:4, 32:].mean(axis=(1, 2))
    second_c = (dimension - rank) * raw[:, 6:8, 32:].mean(axis=(1, 2))
    first = np.stack((first_r, first_c), axis=1)
    second = np.stack((second_r, second_c), axis=1)
    valid = np.isfinite(first + second).all(axis=1) & (first.sum(axis=1) > 0) & (second.sum(axis=1) > 0)
    pi_a = first[valid] / first[valid].sum(axis=1, keepdims=True)
    pi_b = second[valid] / second[valid].sum(axis=1, keepdims=True)
    return {"coverage": float(valid.mean()),
            "Q_alloc": float(np.sqrt(pi_a * pi_b).sum(axis=1).mean()),
            "S_pi": signal_ratio(pi_a[:, 0], pi_b[:, 0]),
            "pi_dominant_mean": float(np.mean((pi_a[:, 0] + pi_b[:, 0]) / 2)),
            "pi_dominant_std": float(np.std((pi_a[:, 0] + pi_b[:, 0]) / 2, ddof=1))}


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_ALLOCATION_RANK_COMPARISON_V5" or
            config["center_count"] != 256 or config["rank_mass_rules"] != [.9, .8] or
            config["allocation_directions_per_center"] != 8 or
            config["hutchinson_probes_per_center"] != 64 or
            config["scale"] != .02 or config["workers"] != 32 or
            config["chunk_size"] != 8 or config["test_data_used"]):
        raise ValueError("V5 allocation rank protocol changed")
    bank_path = root / config["source_bank"]
    verification_path = root / config["source_verification"]
    dataset_path = root / config["dataset"]
    verified = json.loads(verification_path.read_text())
    if (verified["status"] != "PASS_E04J_IEEE_V4_INDEPENDENT_RANK_HYPOTHESIS_NOT_GATE" or
            verified["source_hashes"]["response_bank"] != sha(bank_path) or
            verified["test_data_used"] or verified["full_appendix_j_certified"]):
        raise ValueError("V4 independent rank bank is not verified")
    with np.load(bank_path, allow_pickle=False) as bank:
        indices = bank["center_indices"][:256]
        centers, states = bank["centers"][:256], bank["states"][:256]
        scores, directions = bank["scores"], bank["directions"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if (not np.isin(indices, dataset["train"]).all() or
                not np.array_equal(centers, dataset["q"][indices])):
            raise ValueError("V5 allocation centers are not train-only")
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / len(scores)
    projected, _, _ = project_response_operator(moment)
    projectors, ranks = [], []
    for mass in config["rank_mass_rules"]:
        projector, rank, _ = extract_dominant_response_subspace(projected, mass=mass)
        projectors.append(projector)
        ranks.append(rank)
    if ranks != [verified["rows"][0]["rank"], verified["rows"][1]["rank"]]:
        raise ValueError("V5 rank rules differ from independent V4 audit")
    latent = build_geometry_banks(256, centers.shape[1],
                                  namespace=config["latent_namespace"])
    hutch = scientific_rng("hutchinson", config["hutchinson_namespace"]).choice(
        [-1., 1.], size=(256, 64, centers.shape[1]))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V5 allocation output exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    raw = np.full((2, 256, 8, 64), np.nan)
    tasks = []
    for start in range(0, 256, config["chunk_size"]):
        stop = start + config["chunk_size"]
        tasks.append((start, centers[start:stop], states[start:stop], q_scale,
                      z_scale, retained, projectors,
                      latent.dominant_latent[start:stop],
                      latent.complement_latent[start:stop], hutch[start:stop]))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, values = future.result()
            raw[:, start:start + values.shape[1]] = values
            print(f"V5 allocation responses {start}:{start + values.shape[1]}", flush=True)
    wall = time.perf_counter() - started
    if not np.isfinite(raw).all():
        raise ValueError("V5 physical allocation responses are incomplete")
    bank_out = output / "response_bank.npz"
    np.savez_compressed(bank_out, raw_allocation=raw, center_indices=indices,
                        centers=centers, hutchinson=hutch,
                        dominant_latent=latent.dominant_latent,
                        complement_latent=latent.complement_latent,
                        ranks=np.asarray(ranks))
    rows = []
    for index, mass in enumerate(config["rank_mass_rules"]):
        row = allocation_metrics(raw[index], ranks[index], centers.shape[1])
        rows.append({"mass_rule": mass, "rank": ranks[index], **row,
                     "Q_alloc_pass": row["Q_alloc"] >= config["Q_alloc_threshold"],
                     "S_pi_pass": row["S_pi"] >= config["S_pi_threshold"]})
    report = {"status": "E04J_IEEE_V5_ALLOCATION_RANK_COMPARISON_NOT_CERTIFIED",
              "center_count": 256, "hutchinson_probes_per_center": 64,
              "allocation_directions_per_center": 8,
              "rows": rows, "wall_sec": wall,
              "response_calls": 2 * 256 * 8,
              "test_data_used": False, "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "v4_verification": sha(verification_path),
                                "v4_response_bank": sha(bank_path),
                                "dataset": sha(dataset_path),
                                "response_bank": sha(bank_out),
                                "code": sha(Path(__file__))},
              "scope": "Same 256 train centers and independent 64-probe Hutchinson bank for original 90%-mass versus revised 80%-mass projector allocation. This is a post hoc revised-method diagnostic, not submitted Appendix J certification."}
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
