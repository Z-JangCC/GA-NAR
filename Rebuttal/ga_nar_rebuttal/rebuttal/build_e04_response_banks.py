"""Compute train-only response banks for exploratory E04-R seeds."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.data.geometry import build_geometry_banks
from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2


SCALES = (0.02, 0.01, 0.005, 0.0025)
SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
BANK_SEEDS = (101, 202, 303)
STATUS = "RESPONSE_BANK_PREP_ONLY_GATE_FAILED_NOT_MODEL_RESULT"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_chunk(task):
    system, centers, states, q_scale, z_scale, directions, hutch, retained, start = task
    model = make_system(system)
    scores = np.full((len(centers), len(SCALES), 8), np.nan, dtype=np.float64)
    valid = np.zeros_like(scores, dtype=bool)
    for i, (q, z) in enumerate(zip(centers, states)):
        for scale_index, scale in enumerate(SCALES):
            for direction_index, direction in enumerate(directions[i]):
                if system == "ieee118_acpf":
                    values, ok = response_scores_v2(
                        model, z, q, q_scale, z_scale, retained, direction,
                        scale, hutch[i])
                else:
                    values, ok = estimate_standardized_response_scores(
                        model, z, q, q_scale, z_scale, direction, scale, hutch[i])
                if ok:
                    scores[i, scale_index, direction_index] = float(np.mean(values))
                    valid[i, scale_index, direction_index] = True
    return start, scores, valid


def build_one(workspace: Path, root: Path, system: str, seed: int,
              workers: int, chunk_size: int) -> dict:
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    bank_dir = root / system / str(seed)
    with np.load(bank_dir / "bank.npz", allow_pickle=False) as bank:
        centers, states_reduced = bank["centers"], bank["states_reduced"]
        center_indices = bank["center_indices"]
        removed = bank["removed_output_indices"]
        fixed = bank["fixed_output_values"]
    if system == "ieee118_acpf":
        dataset = workspace / "Rebuttal/ga_nar_rebuttal/data_store/processed/ieee118_acpf_v2/dataset.npz"
    else:
        dataset = release / "data_store/processed" / system / "dataset.npz"
    with np.load(dataset, allow_pickle=False) as data:
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int) if "retained_output_indices" in data else np.arange(data["z"].shape[1])
        if system == "ieee118_acpf":
            states = np.empty((len(states_reduced), int(data["original_output_dimension"])), dtype=np.float64)
            states[:, retained] = states_reduced
            states[:, removed] = fixed
        else:
            states = states_reduced
    directions_bank = build_geometry_banks(
        len(centers), centers.shape[1], namespace=f"E04_R_{system}_{seed}")
    tasks = []
    for start in range(0, len(centers), chunk_size):
        stop = min(start + chunk_size, len(centers))
        tasks.append((system, centers[start:stop], states[start:stop], q_scale,
                      z_scale, directions_bank.directions[start:stop],
                      directions_bank.hutchinson[start:stop], retained, start))
    scores = np.empty((len(centers), 4, 8), dtype=np.float64)
    valid = np.zeros_like(scores, dtype=bool)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(score_chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, chunk_scores, chunk_valid = future.result()
            scores[start:start + len(chunk_scores)] = chunk_scores
            valid[start:start + len(chunk_scores)] = chunk_valid
    if not valid.all() or not np.isfinite(scores).all():
        raise ValueError(f"response coverage failed: {system}/{seed}")
    array_path = bank_dir / "response_bank.npz"
    np.savez_compressed(array_path, scores=scores, valid=valid,
                        directions=directions_bank.directions,
                        hutchinson=directions_bank.hutchinson,
                        center_indices=center_indices, centers=centers, states=states)
    manifest = {"status": STATUS, "experiment_id": "E04_R_EXPLORATORY_RESPONSE_PREP",
                "system": system, "bank_seed": seed, "center_count": len(centers),
                "scales": SCALES, "directions_per_center": 8,
                "dataset_sha256": sha(dataset), "bank_sha256": sha(bank_dir / "bank.npz"),
                "response_bank_sha256": sha(array_path),
                "directions_sha256": hashlib.sha256(np.ascontiguousarray(directions_bank.directions).view(np.uint8)).hexdigest(),
                "center_indices_train_only": True, "all_response_valid": True,
                "model_training_started": False, "model_level_result": False,
                "mse_result": False, "overlap_result": False}
    (bank_dir / "response_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"response bank complete {system}/{seed}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=8)
    args = parser.parse_args()
    workspace, root = args.workspace.resolve(), args.root.resolve()
    records = [build_one(workspace, root, system, seed, args.workers, args.chunk_size)
               for system in SYSTEMS for seed in BANK_SEEDS]
    summary = {"status": STATUS, "experiment_id": "E04_R_EXPLORATORY_RESPONSE_PREP",
               "response_banks": len(records), "systems": 3, "bank_seeds": list(BANK_SEEDS),
               "all_response_valid": all(record["all_response_valid"] for record in records),
               "model_training_started": False, "model_level_result": False,
               "records": records}
    (root / "response_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({key: summary[key] for key in (
        "status", "response_banks", "systems", "bank_seeds", "all_response_valid",
        "model_training_started")}, indent=2))


if __name__ == "__main__":
    main()
