"""Train-only IEEE allocation trace under V18's rank-7 global projector."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator
from ganar.protocol.rng import scientific_rng
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import signal_ratio


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score_chunk(task):
    start, centers, states, q_scale, z_scale, retained, directions_r, directions_c, hutch = task
    from ganar.systems import make_system
    system = make_system("ieee118_acpf")
    raw_r = np.full((len(centers), directions_r.shape[1], hutch.shape[1]), np.nan)
    raw_c = np.full((len(centers), directions_c.shape[1], hutch.shape[1]), np.nan)
    for i, (center, state) in enumerate(zip(centers, states)):
        for source, target in ((directions_r[i], raw_r[i]), (directions_c[i], raw_c[i])):
            for j, direction in enumerate(source):
                values, valid = response_scores_v2(system, state, center, q_scale,
                                                   z_scale, retained, direction, .02, hutch[i])
                if not valid:
                    raise ValueError(f"V19 invalid physical response at center {start+i}")
                target[j] = values
    return start, raw_r, raw_c


def run(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_Q2_IEEE_ALLOCATION_RANK7_V19" or
            config["status"] != "LOCKED_BEFORE_ALLOCATION_TRACE" or
            config["center_count"] != 1024 or config["latent_directions_per_subspace"] != 256 or
            config["hutchinson_probes_per_center"] != 8 or config["scale"] != .02 or
            config["workers"] != 32 or config["test_data_used"] or
            config["appendix_j_certified"] or config["model_training_started"]):
        raise ValueError("V19 protocol changed")
    if (output / "summary.json").is_file():
        raise FileExistsError("V19 output already finalized")
    v18_summary_path = root / config["source_v18_summary"]
    v18_bank_path = root / config["source_v18_bank"]
    state_path, dataset_path = root / config["source_state_bank"], root / config["source_dataset"]
    v18_summary = json.loads(v18_summary_path.read_text())
    if (v18_summary["status"] != "LRKZ_Q2_V18_IEEE_1536_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED" or
            v18_summary["source_hashes"]["response_bank"] != sha(v18_bank_path) or
            v18_summary["test_data_used"] or v18_summary["appendix_j_certified"]):
        raise ValueError("V18 source is not verified")
    with np.load(v18_bank_path, allow_pickle=False) as bank:
        directions, scores = bank["directions"], bank["scores"]
        centers, indices = bank["centers"], bank["center_indices"]
    with np.load(state_path, allow_pickle=False) as state:
        states, hutch = state["states"][:1024], state["hutchinson"][:1024]
    with np.load(dataset_path, allow_pickle=False) as data:
        train, q_scale, z_scale = data["train"].astype(int), data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        if not np.isin(indices, train).all() or not np.array_equal(centers, data["q"][indices]):
            raise ValueError("V19 centers are not train-only")
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / len(centers)
    projected, _, vectors = project_response_operator(moment)
    projector, rank, eigenvalues = extract_dominant_response_subspace(projected)
    if rank != 7:
        raise ValueError(f"V18 rank changed unexpectedly: {rank}")
    eigvals, eigvecs = np.linalg.eigh(projector)
    basis_r, basis_c = eigvecs[:, eigvals > .5], eigvecs[:, eigvals <= .5]
    if basis_r.shape != (99, 7) or basis_c.shape != (99, 92):
        raise ValueError("V19 projector bases have unexpected dimensions")
    rng_r = scientific_rng("latent", config["latent_namespace_dominant"])
    rng_c = scientific_rng("latent", config["latent_namespace_complement"])
    latent_r = rng_r.normal(size=(1024, 256, 7))
    latent_c = rng_c.normal(size=(1024, 256, 92))
    directions_r = np.einsum("ij,nkj->nki", basis_r, latent_r)
    directions_c = np.einsum("ij,nkj->nki", basis_c, latent_c)
    directions_r /= np.linalg.norm(directions_r, axis=-1, keepdims=True)
    directions_c /= np.linalg.norm(directions_c, axis=-1, keepdims=True)
    output.mkdir(parents=True, exist_ok=True)
    raw_r = np.full((1024, 256, 8), np.nan)
    raw_c = np.full((1024, 256, 8), np.nan)
    tasks = []
    for start in range(0, 1024, 8):
        stop = min(start + 8, 1024)
        tasks.append((start, centers[start:stop], states[start:stop], q_scale, z_scale,
                      retained, directions_r[start:stop], directions_c[start:stop], hutch[start:stop]))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(score_chunk, task) for task in tasks]
        done = 0
        for future in as_completed(futures):
            start, values_r, values_c = future.result()
            raw_r[start:start + len(values_r)] = values_r
            raw_c[start:start + len(values_c)] = values_c
            done += len(values_r)
            if done % 128 == 0:
                print(f"V19 {done}/1024 centers", flush=True)
    wall = time.perf_counter() - started
    if not np.isfinite(raw_r).all() or not np.isfinite(raw_c).all():
        raise ValueError("V19 allocation response bank incomplete")
    half_d, half_h = 128, 4
    rank = 7; complement_rank = 92
    tr_a = rank * raw_r[:, :half_d, :half_h].mean(axis=(1, 2))
    tc_a = complement_rank * raw_c[:, :half_d, :half_h].mean(axis=(1, 2))
    tr_b = rank * raw_r[:, half_d:, half_h:].mean(axis=(1, 2))
    tc_b = complement_rank * raw_c[:, half_d:, half_h:].mean(axis=(1, 2))
    valid = np.isfinite(tr_a + tc_a + tr_b + tc_b) & (tr_a + tc_a > 0) & (tr_b + tc_b > 0)
    pi_a = np.stack((tr_a[valid], tc_a[valid]), axis=1)
    pi_b = np.stack((tr_b[valid], tc_b[valid]), axis=1)
    pi_a /= pi_a.sum(axis=1, keepdims=True); pi_b /= pi_b.sum(axis=1, keepdims=True)
    q_alloc = float(np.mean(np.sqrt(pi_a * pi_b).sum(axis=1)))
    s_pi = signal_ratio(pi_a[:, 0], pi_b[:, 0])
    target_pi = np.stack((rank * raw_r.mean(axis=(1, 2)), complement_rank * raw_c.mean(axis=(1, 2))), axis=1)
    target_pi /= target_pi.sum(axis=1, keepdims=True)
    target_path = output / "allocation_trace_bank.npz"
    np.savez_compressed(target_path, centers=centers, center_indices=indices,
                        projector=projector, rank=np.asarray(rank), raw_dominant=raw_r,
                        raw_complement=raw_c, pi=target_pi, valid=valid)
    report = {"status": "LRKZ_Q2_V19_IEEE_ALLOCATION_DIAGNOSTIC_NOT_CERTIFIED",
              "protocol_id": config["protocol_id"], "centers": 1024, "rank": rank,
              "latent_directions_per_subspace": 256, "hutchinson_probes_per_center": 8,
              "valid_fraction": float(valid.mean()), "Q_alloc": q_alloc, "S_pi": s_pi,
              "S_pi_pass": s_pi >= 2, "Q_alloc_pass": q_alloc >= .90,
              "target_pi_dominant_mean": float(target_pi[:, 0].mean()),
              "target_pi_dominant_sd": float(target_pi[:, 0].std(ddof=1)),
              "wall_sec": wall, "test_data_used": False, "appendix_j_certified": False,
              "model_training_started": False,
              "source_hashes": {"config": sha(config_path), "v18_summary": sha(v18_summary_path),
                                "v18_bank": sha(v18_bank_path), "state_bank": sha(state_path),
                                "dataset": sha(dataset_path), "allocation_bank": sha(target_path),
                                "code": sha(Path(__file__))},
              "scope": "Rank-7 allocation using 256 latent directions per subspace, independent direction and Hutchinson halves, and frozen train-only centers. This diagnostic does not certify submitted Appendix J or authorize model training."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(); parser.add_argument("--root", type=Path, required=True); parser.add_argument("--config", type=Path, required=True); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); result = run(args.root.resolve(), args.config.resolve(), args.out.resolve()); print(json.dumps({k: result[k] for k in ("status", "valid_fraction", "Q_alloc", "S_pi", "target_pi_dominant_sd")}, indent=2))


if __name__ == "__main__":
    main()
