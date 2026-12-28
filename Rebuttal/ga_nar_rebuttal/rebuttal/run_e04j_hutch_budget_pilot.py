"""Test whether more independent Hutchinson probes resolve local intensity."""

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


def diagnostics(raw: np.ndarray, directions: np.ndarray, valid: np.ndarray,
                budgets: list[int]) -> list[dict]:
    n, k, d = directions.shape
    half_centers = n // 2
    eps = np.finfo(float).eps
    rows = []
    for count in budgets:
        selected = raw[:, :, :count]
        scores = selected.mean(axis=-1)
        moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / n
        projected, _, _ = project_response_operator(moment)
        _, rank, _ = extract_dominant_response_subspace(projected)
        projectors = []
        for part in (slice(0, half_centers), slice(half_centers, n)):
            part_moment = np.einsum("nk,nki,nkj->ij", scores[part],
                                    directions[part], directions[part]) / half_centers
            _, _, eigenvectors = project_response_operator(part_moment)
            projectors.append(eigenvectors[:, :rank] @ eigenvectors[:, :rank].T)
        raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
        a = d * selected[:, :, :count // 2].mean(axis=(1, 2))
        b = d * selected[:, :, count // 2:].mean(axis=(1, 2))
        normalizer = float(np.mean(np.r_[a, b]))
        rho_a, rho_b = a / (a + normalizer), b / (b + normalizer)
        rows.append({"hutchinson_probes_per_center": count,
                     "directions_per_center": k, "rank": rank,
                     "coverage": float(valid.all(axis=1).mean()),
                     "E_proj": float(np.linalg.norm(projected - raw_operator) /
                                      (np.linalg.norm(raw_operator) + 100 * eps)),
                     "Q_sub": float(np.trace(projectors[0] @ projectors[1]) / rank),
                     "Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
                     "S_rho": signal_ratio(rho_a, rho_b)})
    return rows


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_V2_TRAIN_HUTCH_BUDGET_PILOT_V1" or
            config["center_count"] != 256 or config["new_hutchinson_probes_per_center"] != 56 or
            config["nested_hutchinson_budgets"] != [8, 16, 32, 64] or
            config["scale"] != 0.02 or config["test_data_used"]):
        raise ValueError("Hutchinson-budget pilot config changed")
    source_path = root / config["source_bank"]
    dataset_path = root / config["source_dataset"]
    with np.load(source_path, allow_pickle=False) as source:
        centers = source["centers"][:256]
        states = source["states"][:256]
        directions = source["directions"][:256]
        old_raw = source["raw_scores"][:256, 0]
        old_valid = source["valid"][:256, 0]
        old_hutch = source["hutchinson"][:256]
        indices = source["center_indices"][:256]
    with np.load(dataset_path, allow_pickle=False) as data:
        train = data["train"].astype(int)
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        if not np.isin(indices, train).all() or not np.array_equal(centers, data["q"][indices]):
            raise ValueError("Hutchinson pilot centers are not train-only")
    rng = scientific_rng("hutchinson", config["hutchinson_namespace"])
    new_hutch = rng.choice([-1.0, 1.0], size=(256, 56, centers.shape[1]))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Hutchinson-budget output exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    new_raw = np.full((256, 8, 56), np.nan)
    new_valid = np.zeros((256, 8), dtype=bool)
    tasks = []
    step = config["chunk_size"]
    for start in range(0, 256, step):
        stop = min(start + step, 256)
        tasks.append((start, centers[start:stop], states[start:stop], q_scale,
                      z_scale, retained, directions[start:stop], new_hutch[start:stop],
                      config["scale"]))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, raw, valid = future.result()
            new_raw[start:start + len(raw)] = raw
            new_valid[start:start + len(raw)] = valid
            print(f"Hutchinson pilot centers {start}:{start + len(raw)} complete", flush=True)
    wall = time.perf_counter() - started
    raw = np.concatenate((old_raw, new_raw), axis=-1)
    valid = old_valid & new_valid
    if not valid.all() or not np.isfinite(raw).all():
        raise ValueError("Hutchinson-budget response bank has invalid scores")
    bank_path = output / "response_bank.npz"
    np.savez_compressed(bank_path, raw_scores=raw, valid=valid,
                        directions=directions,
                        hutchinson=np.concatenate((old_hutch, new_hutch), axis=1),
                        center_indices=indices, centers=centers)
    rows = diagnostics(raw, directions, valid, config["nested_hutchinson_budgets"])
    report = {"status": "E04J_IEEE_HUTCH_BUDGET_PILOT_COMPLETE_NOT_CERTIFIED",
              "protocol_id": config["protocol_id"],
              "center_count": 256, "direction_count": 8,
              "hutchinson_budgets": config["nested_hutchinson_budgets"],
              "scale": config["scale"],
              "new_response_calls": 256 * 8,
              "nominal_new_solver_calls": 256 * 8 * 8,
              "new_linear_rhs_actions": 256 * 8 * 2 * 56,
              "wall_sec": wall, "all_response_valid": True,
              "test_data_used": False, "full_appendix_j_certified": False,
              "rows": rows,
              "source_hashes": {"config": sha(config_path), "source_bank": sha(source_path),
                                "dataset": sha(dataset_path), "response_bank": sha(bank_path),
                                "code": sha(Path(__file__))},
              "scope": "Fixed train-only centers and directions, nested 8/16/32/64 independent Hutchinson probes at h=0.02. This is a variance-sensitivity diagnostic, not the full Appendix J certificate."}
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
