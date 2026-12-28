"""Evaluate allocation stability under larger independent Hutchinson banks."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import signal_ratio


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def chunk(task: tuple) -> tuple[int, np.ndarray, np.ndarray]:
    start, centers, states, q_scale, z_scale, retained, directions, hutch, scale = task
    system = make_system("ieee118_acpf")
    raw = np.full((len(centers), 8, hutch.shape[1]), np.nan)
    valid = np.zeros((len(centers), 8), dtype=bool)
    for i, (q, state) in enumerate(zip(centers, states)):
        for j, direction in enumerate(directions[i]):
            scores, ok = response_scores_v2(system, state, q, q_scale, z_scale,
                                            retained, direction, scale, hutch[i])
            if ok:
                raw[i, j] = scores
                valid[i, j] = True
    return start, raw, valid


def metrics(raw: np.ndarray, rank: int, dimension: int,
            moment_trace: float, budgets: list[int]) -> list[dict]:
    eps = np.finfo(float).eps
    floor = 1e-8 * dimension * moment_trace
    rows = []
    for count in budgets:
        selected = raw[:, :, :count]
        half = count // 2
        tr_a = rank / 2 * selected[:, :2, :half].mean(axis=(1, 2))
        tc_a = (dimension - rank) / 2 * selected[:, 4:6, :half].mean(axis=(1, 2))
        tr_b = rank / 2 * selected[:, 2:4, half:].mean(axis=(1, 2))
        tc_b = (dimension - rank) / 2 * selected[:, 6:8, half:].mean(axis=(1, 2))
        valid = (np.isfinite(tr_a + tc_a) & np.isfinite(tr_b + tc_b) &
                 ((tr_a + tc_a) > floor) & ((tr_b + tc_b) > floor))
        first = np.stack((tr_a[valid], tc_a[valid]), axis=1)
        second = np.stack((tr_b[valid], tc_b[valid]), axis=1)
        first /= first.sum(axis=1, keepdims=True)
        second /= second.sum(axis=1, keepdims=True)
        rows.append({"hutchinson_probes_per_center": count,
                     "allocation_directions_per_center": 8,
                     "coverage": float(valid.mean()),
                     "Q_alloc": float(np.sqrt(first * second).sum(axis=1).mean()) if len(first) else None,
                     "S_pi": signal_ratio(first[:, 0], second[:, 0]) if len(first) else None,
                     "sample_count": int(valid.sum()),
                     "full_appendix_j_certified": False})
    return rows


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_V2_TRAIN_ALLOCATION_HUTCH_PILOT_V1" or
            config["center_count"] != 256 or config["nested_hutchinson_budgets"] != [8, 16, 32, 64] or
            config["scale"] != 0.02 or config["test_data_used"]):
        raise ValueError("allocation Hutchinson pilot config changed")
    dataset_path = root / config["dataset"]
    geometry_path = root / config["geometry"]
    meta_path = root / config["geometry_meta"]
    score_path = root / config["score_bank"]
    hutch_path = root / config["hutch_pilot_bank"]
    meta = json.loads(meta_path.read_text())
    projector = np.asarray(meta["projector"], dtype=float)
    rank, dimension = int(meta["rank"]), projector.shape[0]
    with np.load(geometry_path, allow_pickle=False) as geometry:
        base_raw = geometry["raw_allocation"][:256]
        indices = geometry["center_indices"][:256]
        centers = geometry["centers"][:256]
        states = geometry["states"][:256]
    with np.load(score_path, allow_pickle=False) as score:
        if (not np.array_equal(score["center_indices"][:256], indices) or
                not np.array_equal(score["centers"][:256], centers)):
            raise ValueError("allocation and sphere banks use different centers")
        latent_r = score["dominant_latent"][:256]
        latent_c = score["complement_latent"][:256]
        old_hutch = score["hutchinson"][:256]
    with np.load(hutch_path, allow_pickle=False) as pilot:
        hutch = pilot["hutchinson"]
        if (not np.array_equal(pilot["center_indices"], indices) or
                not np.array_equal(hutch[:, :8], old_hutch)):
            raise ValueError("allocation pilot does not reuse the fixed Hutchinson sequence")
    with np.load(dataset_path, allow_pickle=False) as data:
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        if not np.isin(indices, data["train"]).all():
            raise ValueError("allocation pilot centers are not train-only")
    complement = np.eye(dimension) - projector
    directions = np.concatenate((latent_r @ projector.T, latent_c @ complement.T), axis=1)
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("allocation Hutchinson output exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    new_raw = np.full((256, 8, 56), np.nan)
    valid = np.zeros((256, 8), dtype=bool)
    tasks = []
    step = config["chunk_size"]
    for start in range(0, 256, step):
        stop = min(start + step, 256)
        tasks.append((start, centers[start:stop], states[start:stop], q_scale,
                      z_scale, retained, directions[start:stop],
                      hutch[start:stop, 8:], config["scale"]))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, raw, ok = future.result()
            new_raw[start:start + len(raw)] = raw
            valid[start:start + len(raw)] = ok
            print(f"allocation pilot centers {start}:{start + len(raw)} complete", flush=True)
    wall = time.perf_counter() - started
    raw = np.concatenate((base_raw, new_raw), axis=-1)
    if not valid.all() or not np.isfinite(raw).all():
        raise ValueError("allocation Hutchinson pilot has invalid responses")
    bank_path = output / "response_bank.npz"
    np.savez_compressed(bank_path, raw_allocation=raw, valid=valid,
                        directions=directions, hutchinson=hutch,
                        center_indices=indices, centers=centers)
    rows = metrics(raw, rank, dimension, float(np.trace(np.asarray(meta["moment"]))),
                   config["nested_hutchinson_budgets"])
    report = {"status": "E04J_IEEE_ALLOCATION_HUTCH_PILOT_COMPLETE_NOT_CERTIFIED",
              "protocol_id": config["protocol_id"], "center_count": 256,
              "rank": rank, "allocation_directions_per_center": 8,
              "hutchinson_budgets": config["nested_hutchinson_budgets"],
              "scale": config["scale"], "new_response_calls": 256 * 8,
              "nominal_new_solver_calls": 256 * 8 * 8,
              "new_linear_rhs_actions": 256 * 8 * 2 * 56,
              "wall_sec": wall, "all_response_valid": True,
              "test_data_used": False, "full_appendix_j_certified": False,
              "rows": rows,
              "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "geometry": sha(geometry_path), "geometry_meta": sha(meta_path),
                                "score_bank": sha(score_path), "hutch_pilot": sha(hutch_path),
                                "response_bank": sha(bank_path), "code": sha(Path(__file__))},
              "scope": "Train-only allocation directions under nested 8/16/32/64 independent Hutchinson probes. This is a new local signal diagnostic; failed global geometry criteria remain unchanged."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.config, args.out)
    print(json.dumps({"status": report["status"], "wall_sec": report["wall_sec"],
                      "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
