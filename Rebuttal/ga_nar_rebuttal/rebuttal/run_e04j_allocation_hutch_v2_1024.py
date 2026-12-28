"""High-budget independent Hutchinson diagnostic for allocation signal."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import signal_ratio


CONFIG = "configs/e04j_allocation_hutch_v2_1024.json"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def chunk(task):
    start, centers, states, q_scale, z_scale, retained, directions, hutch, scale = task
    system = make_system("ieee118_acpf")
    raw = np.full((len(centers), directions.shape[1], hutch.shape[1]), np.nan)
    for i, (q, state) in enumerate(zip(centers, states)):
        for j, direction in enumerate(directions[i]):
            values, okay = response_scores_v2(system, state, q, q_scale, z_scale,
                                               retained, direction, scale, hutch[i])
            if not okay:
                raise ValueError(f"invalid physical response at local center {i}, direction {j}")
            raw[i, j] = values
    return start, raw


def metrics(raw: np.ndarray, rank: int, budgets: list[int]) -> list[dict]:
    rows = []
    for budget in budgets:
        half = budget // 2
        first_r = rank / 2 * raw[:, :4, :half].mean(axis=(1, 2))
        first_c = (99 - rank) / 2 * raw[:, 4:, :half].mean(axis=(1, 2))
        second_r = rank / 2 * raw[:, :4, half:budget].mean(axis=(1, 2))
        second_c = (99 - rank) / 2 * raw[:, 4:, half:budget].mean(axis=(1, 2))
        first = np.stack((first_r, first_c), axis=1)
        second = np.stack((second_r, second_c), axis=1)
        valid = np.isfinite(first + second).all(axis=1) & (first.sum(axis=1) > 0) & (second.sum(axis=1) > 0)
        first = first[valid] / first[valid].sum(axis=1, keepdims=True)
        second = second[valid] / second[valid].sum(axis=1, keepdims=True)
        rows.append({"hutchinson_probes_per_center": budget,
                     "coverage": float(valid.mean()),
                     "sample_count": int(valid.sum()),
                     "Q_alloc": float(np.sqrt(first * second).sum(axis=1).mean()),
                     "S_pi": signal_ratio(first[:, 0], second[:, 0]),
                     "pi_dominant_mean": float(np.mean((first[:, 0] + second[:, 0]) / 2)),
                     "pi_dominant_sample_sd": float(np.std((first[:, 0] + second[:, 0]) / 2, ddof=1)),
                     "Q_alloc_pass": bool(np.sqrt(first * second).sum(axis=1).mean() >= .90),
                     "S_pi_pass": bool(signal_ratio(first[:, 0], second[:, 0]) >= 2.0),
                     "full_appendix_j_certified": False})
    return rows


def run(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / CONFIG
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_V2_ALLOCATION_HUTCH_1024_DIAGNOSTIC" or
            config["center_count"] != 256 or config["rank"] != 5 or
            config["directions_per_center"] != 8 or config["hutchinson_probes_per_center"] != 1024 or
            config["nested_budgets"] != [64, 128, 256, 512, 1024] or
            config["scale"] != .02 or config["test_data_used"]):
        raise ValueError("V12 allocation protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    dataset_path = root / config["dataset"]
    geometry_path = root / config["geometry"]
    meta_path = root / config["geometry_meta"]
    direction_path = root / config["direction_source"]
    state_path = root / config["state_source"]
    meta = json.loads(meta_path.read_text())
    with np.load(state_path, allow_pickle=False) as state_bank:
        centers = state_bank["centers"][:256]
        states = state_bank["states"][:256]
        center_indices = state_bank["center_indices"][:256]
    with np.load(direction_path, allow_pickle=False) as source:
        source_centers = source["centers"][:256]
        latent_r = source["dominant_latent"][:256, :4]
        latent_c = source["complement_latent"][:256, :4]
    if not np.array_equal(centers, source_centers):
        raise ValueError("V12 center bank differs from locked direction source")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if not np.isin(center_indices, dataset["train"]).all():
            raise ValueError("V12 centers are not train-only")
    projector = np.asarray(meta["projector"], dtype=float)
    complement = np.eye(99) - projector
    directions = np.concatenate((latent_r @ projector.T, latent_c @ complement.T), axis=1)
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    rng = np.random.default_rng(config["hutch_seed"])
    hutch = rng.choice(np.asarray([-1.0, 1.0]), size=(256, 1024, 99), replace=True)
    output.mkdir(parents=True, exist_ok=True)
    tasks = []
    for start in range(0, 256, config["chunk_size"]):
        stop = min(start + config["chunk_size"], 256)
        tasks.append((start, centers[start:stop], states[start:stop], q_scale, z_scale,
                      retained, directions[start:stop], hutch[start:stop], config["scale"]))
    started = time.perf_counter()
    raw = np.full((256, 8, 1024), np.nan)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, values = future.result()
            raw[start:start + len(values)] = values
            print(f"V12 allocation Hutch centers {start}:{start + len(values)} complete", flush=True)
    elapsed = time.perf_counter() - started
    if not np.isfinite(raw).all():
        raise ValueError("V12 response bank has nonfinite values")
    response_path = output / "response_bank.npz"
    np.savez_compressed(response_path, raw_allocation=raw, centers=centers,
                        center_indices=center_indices, directions=directions, hutchinson=hutch)
    rows = metrics(raw, config["rank"], config["nested_budgets"])
    report = {"status": "E04J_IEEE_V12_ALLOCATION_HUTCH_1024_COMPLETE_NOT_CERTIFIED",
              "protocol_id": config["protocol_id"], "center_count": 256,
              "directions_per_center": 8, "hutchinson_probes_per_center": 1024,
              "hutch_seed": config["hutch_seed"], "scale": config["scale"],
              "wall_sec": elapsed, "physical_response_calls": 256 * 8,
              "nominal_rhs_actions": 256 * 8 * 1024 * 2,
              "rows": rows, "test_data_used": False,
              "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "geometry_meta": sha(meta_path), "state_source": sha(state_path),
                                "direction_source": sha(direction_path),
                                "response_bank": sha(response_path), "code": sha(Path(__file__))},
              "scope": "Fixed rank-5 train-only centers and directions with a fresh independent 1024-probe Hutchinson bank. Thresholds are unchanged; this is an allocation signal diagnostic only."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.out)
    print(json.dumps({"status": report["status"], "wall_sec": report["wall_sec"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
