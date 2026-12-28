"""Test whether direction sampling limits IEEE geometry resolution."""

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


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def chunk(task: tuple) -> tuple[int, np.ndarray, np.ndarray]:
    start, centers, states, q_scale, z_scale, retained, directions, hutch, scale = task
    system = make_system("ieee118_acpf")
    raw = np.full((len(centers), directions.shape[1], hutch.shape[1]), np.nan)
    valid = np.zeros((len(centers), directions.shape[1]), dtype=bool)
    for i, (q, state) in enumerate(zip(centers, states)):
        for j, direction in enumerate(directions[i]):
            values, ok = response_scores_v2(system, state, q, q_scale, z_scale,
                                            retained, direction, scale, hutch[i])
            if ok:
                raw[i, j] = values
                valid[i, j] = True
    return start, raw, valid


def signal_ratio(first: np.ndarray, second: np.ndarray) -> float:
    eps = np.finfo(float).eps
    disagreement = float(np.mean((first - second) ** 2))
    signal = max(float(np.var((first + second) / 2)) - disagreement / 2, 0.0)
    return float(np.sqrt(signal / (disagreement / 2 + 100 * eps)))


def diagnostics(scores: np.ndarray, directions: np.ndarray,
                valid: np.ndarray, budgets: list[int]) -> list[dict]:
    n, _, d = directions.shape
    half = n // 2
    eps = np.finfo(float).eps
    rows = []
    for count in budgets:
        selected = scores[:, :count]
        selected_dirs = directions[:, :count]
        moment = np.einsum("nk,nki,nkj->ij", selected, selected_dirs,
                           selected_dirs) / n
        projected, _, _ = project_response_operator(moment)
        _, rank, _ = extract_dominant_response_subspace(projected)
        half_projectors = []
        for part in (slice(0, half), slice(half, n)):
            part_moment = np.einsum("nk,nki,nkj->ij", selected[part],
                                    selected_dirs[part], selected_dirs[part]) / half
            _, _, vectors = project_response_operator(part_moment)
            half_projectors.append(vectors[:, :rank] @ vectors[:, :rank].T)
        raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
        a, b = selected[:, ::2].mean(axis=1), selected[:, 1::2].mean(axis=1)
        normalizer = float(np.mean(np.r_[d * a, d * b]))
        rho_a, rho_b = d * a / (d * a + normalizer), d * b / (d * b + normalizer)
        rows.append({"directions_per_center": count, "rank": rank,
                     "coverage": float(valid[:, :count].all(axis=1).mean()),
                     "E_proj": float(np.linalg.norm(projected - raw_operator) /
                                      (np.linalg.norm(raw_operator) + 100 * eps)),
                     "Q_sub": float(np.trace(half_projectors[0] @ half_projectors[1]) / rank),
                     "Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
                     "S_rho": signal_ratio(rho_a, rho_b)})
    return rows


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_V2_TRAIN_DIRECTION_BUDGET_PILOT_V1" or
            config["center_count"] != 256 or config["new_directions_per_center"] != 56 or
            config["nested_direction_budgets"] != [8, 16, 32, 64] or
            config["scale"] != 0.02 or config["test_data_used"]):
        raise ValueError("direction-budget pilot config changed")
    source_path = root / config["source_bank"]
    dataset_path = root / config["source_dataset"]
    with np.load(source_path, allow_pickle=False) as source:
        centers = source["centers"][:256]
        states = source["states"][:256]
        base_directions = source["directions"][:256]
        base_raw = source["raw_scores"][:256, 0]
        base_valid = source["valid"][:256, 0]
        hutch = source["hutchinson"][:256]
        center_indices = source["center_indices"][:256]
    with np.load(dataset_path, allow_pickle=False) as data:
        train = data["train"].astype(int)
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        if (not np.isin(center_indices, train).all() or
                not np.array_equal(centers, data["q"][center_indices])):
            raise ValueError("direction-budget centers are not train-only")
    rng = scientific_rng("sphere_direction", config["direction_namespace"])
    new_directions = rng.normal(size=(256, 56, centers.shape[1]))
    new_directions /= np.linalg.norm(new_directions, axis=-1, keepdims=True)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("direction-budget output exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    tasks = []
    step = config["chunk_size"]
    for start in range(0, len(centers), step):
        stop = min(start + step, len(centers))
        tasks.append((start, centers[start:stop], states[start:stop], q_scale,
                      z_scale, retained, new_directions[start:stop],
                      hutch[start:stop], config["scale"]))
    new_raw = np.full((256, 56, 8), np.nan)
    new_valid = np.zeros((256, 56), dtype=bool)
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, raw, valid = future.result()
            new_raw[start:start + len(raw)] = raw
            new_valid[start:start + len(raw)] = valid
            print(f"direction pilot centers {start}:{start + len(raw)} complete", flush=True)
    elapsed = time.perf_counter() - started
    directions = np.concatenate((base_directions, new_directions), axis=1)
    raw_scores = np.concatenate((base_raw, new_raw), axis=1)
    valid = np.concatenate((base_valid, new_valid), axis=1)
    scores = raw_scores.mean(axis=-1)
    if not valid.all() or not np.isfinite(raw_scores).all():
        raise ValueError("direction-budget response bank has invalid or nonfinite scores")
    bank_path = output / "response_bank.npz"
    np.savez_compressed(bank_path, scores=scores, raw_scores=raw_scores,
                        directions=directions, valid=valid,
                        center_indices=center_indices, centers=centers)
    rows = diagnostics(scores, directions, valid, config["nested_direction_budgets"])
    report = {"status": "E04J_IEEE_DIRECTION_BUDGET_PILOT_COMPLETE_NOT_CERTIFIED",
              "protocol_id": config["protocol_id"],
              "center_count": len(centers), "direction_budgets": config["nested_direction_budgets"],
              "scale": config["scale"], "hutchinson_probes_per_center": hutch.shape[1],
              "new_response_calls": 256 * 56,
              "nominal_new_solver_calls": 256 * 56 * 8,
              "wall_sec": elapsed, "all_response_valid": True,
              "test_data_used": False,
              "full_appendix_j_certified": False,
              "rows": rows,
              "source_hashes": {"config": sha(config_path), "source_bank": sha(source_path),
                                "dataset": sha(dataset_path), "response_bank": sha(bank_path),
                                "code": sha(Path(__file__))},
              "scope": "Fixed train-only centers and nested 8/16/32/64 direction budgets, with common Hutchinson probes at h=0.02. This is a variance-sensitivity diagnostic, not the prespecified full Appendix J certificate."}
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
