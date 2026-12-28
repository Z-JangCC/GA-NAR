"""Validate a fixed rank-mass hypothesis on disjoint train-only IEEE centers."""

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
from rebuttal.run_e04j_direction_budget_pilot import chunk, signal_ratio


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metrics(scores: np.ndarray, directions: np.ndarray,
            mass: float) -> dict:
    n, _, d = directions.shape
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / n
    projected, eigenvalues, _ = project_response_operator(moment)
    _, rank, _ = extract_dominant_response_subspace(projected, mass=mass)
    half_vectors = []
    for part in (slice(0, n // 2), slice(n // 2, n)):
        half_moment = np.einsum("nk,nki,nkj->ij", scores[part],
                                directions[part], directions[part]) / (n // 2)
        _, _, vectors = project_response_operator(half_moment)
        half_vectors.append(vectors[:, :rank])
    overlap = float(np.linalg.norm(half_vectors[0].T @ half_vectors[1]) ** 2 / rank)
    raw = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
    e_proj = float(np.linalg.norm(projected - raw) /
                   (np.linalg.norm(raw) + 100 * np.finfo(float).eps))
    return {"mass_rule": mass, "rank": rank,
            "captured_projected_mass": float(eigenvalues[:rank].sum()),
            "E_proj": e_proj, "E_proj_pass": e_proj <= 0.25,
            "Q_sub": overlap, "Q_sub_pass": overlap >= 0.90}


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_RANK_MASS_HOLDOUT_V4" or
            config["center_count"] != 1024 or
            config["directions_per_center"] != 256 or
            config["hutchinson_probes_per_center"] != 8 or
            config["scale"] != 0.02 or
            config["original_projected_mass_rule"] != .90 or
            config["independent_hypothesis_projected_mass_rule"] != .80 or
            config["E_proj_threshold"] != .25 or config["Q_sub_threshold"] != .90 or
            config["workers"] != 32 or config["chunk_size"] != 8 or
            config["test_data_used"]):
        raise ValueError("V4 rank holdout protocol changed")
    source_path = root / config["discovery_response_bank"]
    hypothesis_path = root / config["discovery_rank_audit"]
    dataset_path = root / config["source_dataset"]
    hypothesis = json.loads(hypothesis_path.read_text())
    if (hypothesis["status"] != "E04J_IEEE_POST_HOC_RANK_SENSITIVITY_NOT_GATE" or
            hypothesis["source_hashes"]["v3_response_bank"] != sha(source_path) or
            hypothesis["independent_validation_hypothesis_mass_rule"] != .80 or
            hypothesis["test_data_used"] or hypothesis["full_appendix_j_certified"]):
        raise ValueError("V4 rank hypothesis is not frozen from V3")
    with np.load(source_path, allow_pickle=False) as discovery:
        excluded = set(discovery["center_indices"].astype(int).tolist())
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z = dataset["q"], dataset["z"]
        train, val, test = (dataset[key].astype(int) for key in ("train", "val", "test"))
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        removed = dataset["removed_output_indices"].astype(int)
        fixed = dataset["fixed_output_values"]
        full_z = np.empty((len(z), int(dataset["original_output_dimension"])))
        full_z[:, retained], full_z[:, removed] = z, fixed
    eligible = np.asarray(sorted(set(train.tolist()) - excluded), dtype=int)
    indices = np.sort(np.random.default_rng(config["center_seed"]).choice(
        eligible, 1024, replace=False))
    if (np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            set(indices.tolist()) & excluded):
        raise ValueError("V4 centers overlap discovery, validation or test")
    centers, states = q[indices], full_z[indices]
    directions = scientific_rng("sphere_direction", config["direction_namespace"]).normal(
        size=(1024, 256, q.shape[1]))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    hutch = build_geometry_banks(1024, q.shape[1],
                                 namespace=config["hutchinson_namespace"]).hutchinson
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V4 holdout output exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    raw = np.full((1024, 256, 8), np.nan)
    valid = np.zeros((1024, 256), dtype=bool)
    tasks = []
    for start in range(0, 1024, config["chunk_size"]):
        stop = start + config["chunk_size"]
        tasks.append((start, centers[start:stop], states[start:stop], q_scale,
                      z_scale, retained, directions[start:stop], hutch[start:stop],
                      config["scale"]))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, values, okay = future.result()
            raw[start:start + len(values)] = values
            valid[start:start + len(values)] = okay
            print(f"V4 holdout responses {start}:{start + len(values)}", flush=True)
    wall = time.perf_counter() - started
    if not valid.all() or not np.isfinite(raw).all():
        raise ValueError("V4 holdout physical responses are incomplete")
    scores = raw.mean(axis=-1)
    original = metrics(scores, directions, .90)
    hypothesis_result = metrics(scores, directions, .80)
    first = 99 * raw[:, :, :4].mean(axis=(1, 2))
    second = 99 * raw[:, :, 4:].mean(axis=(1, 2))
    normalizer = float(np.mean(np.r_[first, second]))
    rho_a, rho_b = first / (first + normalizer), second / (second + normalizer)
    bank_path = output / "response_bank.npz"
    np.savez_compressed(bank_path, center_indices=indices, centers=centers,
                        states=states, directions=directions, hutchinson=hutch,
                        scores=scores, raw_scores=raw, valid=valid)
    report = {"status": "E04J_IEEE_V4_INDEPENDENT_RANK_HYPOTHESIS_DIAGNOSTIC",
              "center_count": 1024, "direction_count": 256,
              "discovery_center_overlap": 0,
              "original_90_percent": original,
              "post_hoc_80_percent_holdout": hypothesis_result,
              "S_rho_independent_hutch": signal_ratio(rho_a, rho_b),
              "new_response_calls": 1024 * 256,
              "nominal_solver_calls": 1024 * 256 * 8,
              "wall_sec": wall, "test_data_used": False,
              "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "discovery_bank": sha(source_path),
                                "hypothesis_audit": sha(hypothesis_path),
                                "dataset": sha(dataset_path),
                                "response_bank": sha(bank_path),
                                "score_worker_code": sha(Path(__file__).with_name("run_e04j_direction_budget_pilot.py")),
                                "code": sha(Path(__file__))},
              "scope": "A rank-mass hypothesis selected after V3 is tested once on 1024 disjoint train centers with independent directions/Hutchinson probes. The original 90%-mass rule is reported alongside. This cannot retroactively certify Appendix J and does not measure allocation S_pi."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.config, args.out)
    print(json.dumps({"status": report["status"],
                      "original_90_percent": report["original_90_percent"],
                      "post_hoc_80_percent_holdout": report["post_hoc_80_percent_holdout"]}, indent=2))


if __name__ == "__main__":
    main()
