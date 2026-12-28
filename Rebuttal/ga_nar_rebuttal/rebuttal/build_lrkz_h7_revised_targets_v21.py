"""Build train-only exact-trace rho/pi for Kuramoto and Heat, including random P."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def random_seed(protocol: str, system: str, seed: int) -> int:
    value = f"{protocol}|{system}|{seed}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "little")


def one_center(task: tuple) -> tuple[int, np.ndarray, float]:
    system_name, index, q, z, q_scale, z_scale, bases, scale = task
    system = make_system(system_name)
    dimension = len(q)
    probes = math.sqrt(dimension) * np.eye(dimension)
    scores = np.empty((len(bases), dimension), dtype=np.float64)
    for variant, directions in enumerate(bases):
        for direction_id, direction in enumerate(directions):
            raw, valid = estimate_standardized_response_scores(
                system, z, q, q_scale, z_scale, direction, scale, probes)
            if not valid:
                raise ValueError(f"invalid response: {system_name}/{index}/{variant}/{direction_id}")
            scores[variant, direction_id] = float(np.mean(raw))
    residual = float(np.linalg.norm(system.residual(z, q)) / math.sqrt(system.state_dimension))
    return index, scores, residual


def build(root: Path, config_path: Path, output: Path, system: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_REVISED_EXACT_TRACE_V21" or
            config["status"] != "LOCKED_BEFORE_H7_TARGET_CONSTRUCTION" or
            system not in ("kuramoto64", "nonlinear_heat_fem") or
            config["seeds"] != [0, 1, 2] or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["scale"] != .02 or config["test_used_for_selection"] or
            config["appendix_j_certified"] or config["paper_faithful_submitted_claim"]):
        raise ValueError("V21 target protocol changed")
    if (output / "summary.json").exists():
        raise FileExistsError("V21 target output already finalized")
    release = root / config["source_release"]
    dataset_path = release / "data_store/processed" / system / "dataset.npz"
    geometry_path = release / "data_store/geometry" / system / "geometry.npz"
    metadata_path = geometry_path.with_suffix(".json")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        train, val, test = (dataset[name].astype(int) for name in ("train", "val", "test"))
        q, z = dataset["q"], dataset["z"]
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
    with np.load(geometry_path, allow_pickle=False) as geometry:
        centers, states = geometry["centers"], geometry["states"]
    metadata = json.loads(metadata_path.read_text())
    physical_projector = np.asarray(metadata["projector"], dtype=np.float64)
    rank = int(metadata["rank"])
    dimension = centers.shape[1]
    if (len(centers) != config["center_count"][system] or
            not np.allclose(physical_projector @ physical_projector, physical_projector, atol=1e-10) or
            abs(np.trace(physical_projector) - rank) > 1e-10):
        raise ValueError("archived projector is invalid")
    train_rows = {row.tobytes() for row in np.ascontiguousarray(q[train])}
    center_rows = [row.tobytes() for row in np.ascontiguousarray(centers)]
    if (len(set(center_rows)) != len(center_rows) or
            any(row not in train_rows for row in center_rows) or
            any(row.tobytes() in set(center_rows) for row in np.ascontiguousarray(q[test]))):
        raise ValueError("geometry centers are not unique train-only inputs")
    eigenvalues, eigenvectors = np.linalg.eigh(physical_projector)
    physical_basis = np.concatenate((eigenvectors[:, eigenvalues > .5].T,
                                     eigenvectors[:, eigenvalues <= .5].T))
    if physical_basis.shape != (dimension, dimension) or not np.allclose(
            physical_basis @ physical_basis.T, np.eye(dimension), atol=1e-10):
        raise ValueError("physical subspace basis is not orthonormal")
    projectors = [physical_projector]
    bases = [physical_basis]
    for seed in config["seeds"]:
        rng = np.random.default_rng(random_seed(config["protocol_id"], system, seed))
        basis, _ = np.linalg.qr(rng.normal(size=(dimension, dimension)))
        projector = basis[:, :rank] @ basis[:, :rank].T
        projectors.append(projector)
        bases.append(basis.T)
    tasks = [(system, index, center, state, q_scale, z_scale, bases, config["scale"])
             for index, (center, state) in enumerate(zip(centers, states))]
    scores = np.full((len(bases), len(centers), dimension), np.nan)
    residuals = np.full(len(centers), np.nan)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=32) as executor:
        futures = [executor.submit(one_center, task) for task in tasks]
        done = 0
        for future in as_completed(futures):
            index, result, residual = future.result()
            scores[:, index] = result
            residuals[index] = residual
            done += 1
            if done % 128 == 0:
                print(f"{system}: {done}/{len(centers)}", flush=True)
    if not np.isfinite(scores).all() or np.any(scores < 0) or residuals.max() > 1e-8:
        raise ValueError("exact-trace bank incomplete or center state invalid")
    totals = scores.sum(axis=2)
    denominator = totals[0].mean()
    rho = totals[0] / (totals[0] + denominator)
    pi = np.stack((scores[:, :, :rank].sum(axis=2) / totals,
                   scores[:, :, rank:].sum(axis=2) / totals), axis=-1)
    relative_trace_gap = np.abs(totals[1:] - totals[0]) / (totals[0] + 1e-12)
    output.mkdir(parents=True, exist_ok=True)
    bank_path = output / "targets.npz"
    np.savez_compressed(bank_path, centers=centers, rho=rho, pi=pi,
                        projectors=np.stack(projectors), scores=scores,
                        center_residuals=residuals)
    report = {
        "status": "LRKZ_H7_V21_REAL_EXACT_TRACE_TARGETS_EXPLORATORY",
        "system": system, "centers": len(centers), "dimension": dimension,
        "rank": rank, "scale": config["scale"],
        "rho_sd": float(np.std(rho, ddof=1)),
        "physical_pi_dominant_sd": float(np.std(pi[0, :, 0], ddof=1)),
        "random_pi_dominant_sd": np.std(pi[1:, :, 0], axis=1, ddof=1).tolist(),
        "max_total_trace_relative_gap": float(relative_trace_gap.max()),
        "max_center_residual": float(residuals.max()),
        "wall_sec": time.perf_counter() - started,
        "train_centers_only": True, "test_data_used": False,
        "appendix_j_certified": False, "paper_faithful_submitted_claim": False,
        "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                          "geometry": sha(geometry_path), "geometry_metadata": sha(metadata_path),
                          "targets": sha(bank_path), "code": sha(Path(__file__))},
        "claim_boundary": "Revised exact-trace target bank with physical and seed-matched random projectors on the archived train-center set. Original Appendix J remains failed; target construction does not imply model benefit.",
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", choices=("kuramoto64", "nonlinear_heat_fem"), required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.config.resolve(), args.out.resolve(), args.system)
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "centers", "rank", "rho_sd",
                       "physical_pi_dominant_sd", "max_total_trace_relative_gap")}, indent=2))


if __name__ == "__main__":
    main()
