"""1024-center allocation signal diagnostic with independent 1024-probe bank."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.data.geometry import build_geometry_banks
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import signal_ratio


CONFIG = "configs/e04j_allocation_hutch_v3_1024centers.json"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def chunk(task):
    start, centers, states, q_scale, z_scale, retained, directions, hutch, scale = task
    system = make_system("ieee118_acpf")
    raw = np.full((len(centers), 8, hutch.shape[1]), np.nan)
    for i, (q, state) in enumerate(zip(centers, states)):
        for j, direction in enumerate(directions[i]):
            values, okay = response_scores_v2(system, state, q, q_scale, z_scale,
                                               retained, direction, scale, hutch[i])
            if not okay:
                raise ValueError(f"invalid response at center {start+i}, direction {j}")
            raw[i, j] = values
    return start, raw


def metrics(raw: np.ndarray, rank: int, budgets: list[int]) -> list[dict]:
    rows = []
    for budget in budgets:
        half = budget // 2
        a_r = rank / 2 * raw[:, :4, :half].mean(axis=(1, 2))
        a_c = (99 - rank) / 2 * raw[:, 4:, :half].mean(axis=(1, 2))
        b_r = rank / 2 * raw[:, :4, half:budget].mean(axis=(1, 2))
        b_c = (99 - rank) / 2 * raw[:, 4:, half:budget].mean(axis=(1, 2))
        first, second = np.stack((a_r, a_c), axis=1), np.stack((b_r, b_c), axis=1)
        valid = np.isfinite(first + second).all(axis=1) & (first.sum(1) > 0) & (second.sum(1) > 0)
        first, second = first[valid] / first[valid].sum(1, keepdims=True), second[valid] / second[valid].sum(1, keepdims=True)
        q_alloc = float(np.sqrt(first * second).sum(1).mean())
        s_pi = signal_ratio(first[:, 0], second[:, 0])
        rows.append({"hutchinson_probes_per_center": budget, "coverage": float(valid.mean()),
                     "sample_count": int(valid.sum()), "Q_alloc": q_alloc, "S_pi": s_pi,
                     "pi_dominant_mean": float(np.mean((first[:, 0] + second[:, 0]) / 2)),
                     "pi_dominant_sample_sd": float(np.std((first[:, 0] + second[:, 0]) / 2, ddof=1)),
                     "Q_alloc_pass": q_alloc >= .90, "S_pi_pass": s_pi >= 2.0,
                     "full_appendix_j_certified": False})
    return rows


def run(root: Path, output: Path) -> dict:
    root, output = root.resolve(), output.resolve()
    config_path = root / CONFIG
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_V3_ALLOCATION_HUTCH_1024CENTERS_DIAGNOSTIC" or
            config["center_count"] != 1024 or config["rank"] != 5 or
            config["directions_per_center"] != 8 or config["hutchinson_probes_per_center"] != 1024 or
            config["nested_budgets"] != [64, 128, 256, 512, 1024] or config["test_data_used"]):
        raise ValueError("V13 allocation protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    dataset_path = root / config["dataset"]
    state_path = root / config["state_source"]
    meta_path = root / config["geometry_meta"]
    with np.load(state_path, allow_pickle=False) as bank:
        centers, states, center_indices = bank["centers"][:1024], bank["states"][:1024], bank["center_indices"][:1024]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if not np.isin(center_indices, dataset["train"]).all():
            raise ValueError("V13 centers are not train-only")
    meta = json.loads(meta_path.read_text())
    projector = np.asarray(meta["projector"], dtype=float)
    geometry = build_geometry_banks(1024, 99, namespace=config["direction_namespace"])
    directions = np.concatenate((geometry.dominant_latent[:, :4] @ projector.T,
                                 geometry.complement_latent[:, :4] @ (np.eye(99) - projector).T), axis=1)
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    rng = np.random.default_rng(config["hutch_seed"])
    hutch = rng.choice(np.asarray([-1., 1.]), size=(1024, 1024, 99), replace=True)
    output.mkdir(parents=True, exist_ok=True)
    tasks = []
    for start in range(0, 1024, config["chunk_size"]):
        stop = min(start + config["chunk_size"], 1024)
        tasks.append((start, centers[start:stop], states[start:stop], q_scale, z_scale,
                      retained, directions[start:stop], hutch[start:stop], config["scale"]))
    started = time.perf_counter()
    raw = np.full((1024, 8, 1024), np.nan)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, values = future.result()
            raw[start:start + len(values)] = values
            print(f"V13 allocation Hutch centers {start}:{start + len(values)} complete", flush=True)
    elapsed = time.perf_counter() - started
    if not np.isfinite(raw).all():
        raise ValueError("V13 response bank has nonfinite values")
    response_path = output / "response_bank.npz"
    np.savez_compressed(response_path, raw_allocation=raw, centers=centers,
                        center_indices=center_indices, directions=directions, hutchinson=hutch)
    rows = metrics(raw, 5, config["nested_budgets"])
    report = {"status": "E04J_IEEE_V13_ALLOCATION_HUTCH_1024CENTERS_COMPLETE_NOT_CERTIFIED",
              "protocol_id": config["protocol_id"], "center_count": 1024,
              "directions_per_center": 8, "hutchinson_probes_per_center": 1024,
              "hutch_seed": config["hutch_seed"], "wall_sec": elapsed,
              "physical_response_calls": 1024 * 8, "nominal_rhs_actions": 1024 * 8 * 1024 * 2,
              "rows": rows, "test_data_used": False, "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "state_source": sha(state_path), "geometry_meta": sha(meta_path),
                                "response_bank": sha(response_path), "code": sha(Path(__file__))},
              "scope": "All 1024 train-only centers with a fresh independent 1024-probe Hutchinson bank and fixed rank-5 projector. Thresholds unchanged; diagnostic only."}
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
