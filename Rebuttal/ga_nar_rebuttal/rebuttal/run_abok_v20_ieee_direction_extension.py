"""Measure whether larger direction budgets stabilize V19's global projector."""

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
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(scores: np.ndarray, directions: np.ndarray, budget: int, mass: float) -> dict:
    n, _, d = directions.shape
    selected, selected_dirs = scores[:, :budget], directions[:, :budget]
    with threadpool_limits(limits=1):
        moment = np.einsum("nk,nki,nkj->ij", selected, selected_dirs, selected_dirs) / n
        projected, _, _ = project_response_operator(moment)
        _, rank, _ = extract_dominant_response_subspace(projected, mass=mass)
        halves = []
        for part in (slice(0, n // 2), slice(n // 2, n)):
            half_moment = np.einsum("nk,nki,nkj->ij", selected[part],
                                    selected_dirs[part], selected_dirs[part]) / (n // 2)
            halves.append(project_response_operator(half_moment)[2][:, :rank])
        q_sub = float(np.linalg.norm(halves[0].T @ halves[1]) ** 2 / rank)
    raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
    e_proj = float(np.linalg.norm(projected - raw_operator) /
                   (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps))
    return {"directions_per_center": budget, "rank": rank,
            "Q_sub": q_sub, "Q_sub_pass": q_sub >= .90,
            "E_proj": e_proj, "E_proj_pass": e_proj <= .25}


def run(root: Path, config_path: Path, out: Path, dry_run: bool) -> dict:
    root, config_path, out = root.resolve(), config_path.resolve(), out.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_V20_IEEE_DIRECTION_BUDGET_SENSITIVITY" or
            config["additional_directions_per_center"] != 768 or
            config["nested_direction_budgets"] != [256, 512, 1024] or
            config["center_count"] != 1024 or config["rank_mass_rule"] != .8 or
            config["scale"] != .02 or config["test_used"] or config["gate_certification"]):
        raise ValueError("V20 protocol differs")
    summary_path = root / config["source_v19_summary"]
    summary = json.loads(summary_path.read_text())
    base_path = root / config["source_v19_global_bank"]
    dataset_path = root / config["source_dataset"]
    if (summary["status"] != "V19_REVISED_GATE_FAIL" or
            summary["passes"]["Q_sub"] or summary["test_used_for_selection"] or
            summary["source_hashes"]["global_bank"] != sha(base_path) or
            summary["source_hashes"]["dataset"] != sha(dataset_path)):
        raise ValueError("V19 source bank is not the locked failed-gate bank")
    with np.load(base_path, allow_pickle=False) as bank:
        indices, centers, states = (bank[name] for name in
                                    ("center_indices", "centers", "states"))
        base_dirs, base_hutch, base_raw = (bank[name] for name in
                                           ("directions", "hutchinson", "raw_scores"))
    with np.load(dataset_path, allow_pickle=False) as ds:
        q_scale, z_scale = ds["q_scale"], ds["z_scale"]
        retained = ds["retained_output_indices"].astype(int)
        train, val, test = (ds[name].astype(int) for name in ("train", "val", "test"))
    if (len(indices) != 1024 or base_dirs.shape != (1024, 256, 99) or
            base_hutch.shape != (1024, 8, 99) or not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size):
        raise ValueError("V20 source centers or probes differ")
    hashes = {"config": sha(config_path), "v19_summary": sha(summary_path),
              "v19_global_bank": sha(base_path), "dataset": sha(dataset_path),
              "worker": sha(Path(chunk.__code__.co_filename)), "code": sha(Path(__file__))}
    if dry_run:
        return {"status": "V20_DRY_RUN", "center_count": len(indices),
                "new_response_calls": len(indices) * config["additional_directions_per_center"],
                "source_sha256": hashes}
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    n, d = centers.shape
    new_dirs = scientific_rng("sphere_direction", config["new_direction_namespace"]).normal(
        size=(n, config["additional_directions_per_center"], d))
    new_dirs /= np.linalg.norm(new_dirs, axis=-1, keepdims=True)
    new_raw = np.full((n, new_dirs.shape[1], base_hutch.shape[1]), np.nan)
    new_valid = np.zeros((n, new_dirs.shape[1]), dtype=bool)
    step = config["chunk_size"]
    tasks = [(start, centers[start:start + step], states[start:start + step],
              q_scale, z_scale, retained, new_dirs[start:start + step],
              base_hutch[start:start + step], config["scale"])
             for start in range(0, n, step)]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, raw, valid = future.result()
            new_raw[start:start + len(raw)] = raw
            new_valid[start:start + len(raw)] = valid
    elapsed = time.perf_counter() - started
    if not new_valid.all() or not np.isfinite(new_raw).all():
        raise ValueError("V20 physical responses incomplete")
    extension_path = out / "extension_bank.npz"
    np.savez_compressed(extension_path, center_indices=indices,
                        directions=new_dirs, raw_scores=new_raw, valid=new_valid)
    directions = np.concatenate((base_dirs, new_dirs), axis=1)
    scores = np.concatenate((base_raw, new_raw), axis=1).mean(axis=-1)
    rows = [measure(scores, directions, count, config["rank_mass_rule"])
            for count in config["nested_direction_budgets"]]
    report = {"status": "V20_DIRECTION_BUDGET_SENSITIVITY_COMPLETE_NOT_GATE",
              "protocol_id": config["protocol_id"], "rows": rows,
              "wall_sec": elapsed, "new_response_calls": n * new_dirs.shape[1],
              "center_count": n, "test_used": False, "gate_certification": False,
              "source_sha256": {**hashes, "extension_bank": sha(extension_path)},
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
