"""Build train-only Heat rho/pi targets for three independent response banks."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.data.geometry import GeometryBanks, build_geometry_banks
from ganar.nrgd.build_geometry import _allocation_chunk
from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)
from ganar.nrgd.local_descriptors import estimate_local_response_intensity


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def one_bank(workspace: Path, root: Path, config: dict,
             bank_seed: int, output: Path) -> dict:
    system = config["system"]
    dataset_path = (workspace / config["source_release"] /
                    "data_store/processed" / system / "dataset.npz")
    response_dir = (root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP" /
                    system / str(bank_seed))
    response_path = response_dir / "response_bank.npz"
    response_manifest = json.loads((response_dir / "response_manifest.json").read_text())
    if (response_manifest["response_bank_sha256"] != sha(response_path) or
            response_manifest["dataset_sha256"] != sha(dataset_path) or
            not response_manifest["center_indices_train_only"]):
        raise ValueError(f"Heat response-bank provenance differs: {bank_seed}")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z = dataset["q"], dataset["z"]
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        train, val, test = (dataset[name].astype(int) for name in
                            ("train", "val", "test"))
    with np.load(response_path, allow_pickle=False) as saved:
        centers, states = saved["centers"], saved["states"]
        indices = saved["center_indices"].astype(int)
        scores, directions, hutch = saved["scores"], saved["directions"], saved["hutchinson"]
        valid = saved["valid"]
    n = config["geometry_centers_per_bank"]
    if (len(indices) != n or scores.shape != (n, 4, 8) or
            hutch.shape != (n, 8, q.shape[1]) or
            not valid.all() or not np.isfinite(scores).all() or
            not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices]) or
            not np.allclose(states, z[indices], rtol=0, atol=1e-12)):
        raise ValueError(f"Heat response bank violates fixed train-only protocol: {bank_seed}")
    generated = build_geometry_banks(n, q.shape[1], namespace=f"E04_R_{system}_{bank_seed}")
    if (not np.array_equal(generated.directions, directions) or
            not np.array_equal(generated.hutchinson, hutch)):
        raise ValueError(f"Heat allocation RNG bank does not match response bank: {bank_seed}")
    selected = scores[:, 0]
    moment = np.einsum("nk,nki,nkj->ij", selected, directions, directions) / n
    projector, rank, _ = extract_dominant_response_subspace(project_response_operator(moment)[0])
    rho, normalizer = estimate_local_response_intensity(selected, q.shape[1])
    chunk_size = 32
    tasks = []
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        subset = GeometryBanks(generated.directions[start:stop],
                               generated.hutchinson[start:stop],
                               generated.dominant_latent[start:stop],
                               generated.complement_latent[start:stop])
        tasks.append((start, (system, centers[start:stop], states[start:stop],
                              q_scale, z_scale, projector,
                              config["descriptor_scale"], subset)))
    allocation = np.full((n, 2), np.nan)
    valid_allocation = np.zeros(n, dtype=bool)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["allocation_workers"]) as pool:
        futures = {pool.submit(_allocation_chunk, task): start for start, task in tasks}
        for future in as_completed(futures):
            start = futures[future]
            taus, valid_chunk, _ = future.result()
            allocation[start:start + len(taus)] = taus
            valid_allocation[start:start + len(taus)] = valid_chunk
    wall = time.perf_counter() - started
    if (not valid_allocation.all() or not np.isfinite(allocation).all() or
            np.any(allocation <= 0) or not np.isfinite(rho).all()):
        raise ValueError(f"Heat allocation targets are incomplete: {bank_seed}")
    pi = allocation / allocation.sum(axis=1, keepdims=True)
    bank_out = output / system / str(bank_seed)
    if bank_out.exists() and any(bank_out.iterdir()):
        raise FileExistsError(f"target bank exists: {bank_out}")
    bank_out.mkdir(parents=True, exist_ok=True)
    target_path = bank_out / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        projector=projector, rho=rho, pi=pi,
                        raw_allocation=allocation, rho_normalizer=normalizer)
    result = {"system": system, "bank_seed": bank_seed,
              "centers": n, "rank": rank, "allocation_wall_sec": wall,
              "response_scales": config["response_scales"],
              "descriptor_scale": config["descriptor_scale"],
              "response_directions_per_center": 8,
              "allocation_directions_per_center": 8,
              "hutchinson_probes_per_center": 8,
              "train_only": True, "test_used": False,
              "geometry_gate_certified": False,
              "source_sha256": {"dataset": sha(dataset_path),
                                "response_bank": sha(response_path),
                                "targets": sha(target_path),
                                "code": sha(Path(__file__))}}
    (bank_out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    workspace, config_path, out = (path.resolve() for path in
                                   (args.workspace, args.config, args.out))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q2_HEAT_MAINSTYLE_BANK_TARGETS_V1" or
            config["system"] != "nonlinear_heat_fem" or
            config["bank_seeds"] != [101, 202, 303] or
            config["geometry_centers_per_bank"] != 512 or
            config["response_scales"] != [0.02, 0.01, 0.005, 0.0025] or
            config["allocation_workers"] != 16 or
            config["test_used_for_target_construction"] or
            config["paper_faithful_result"]):
        raise ValueError("Heat main-style target protocol changed")
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", "system": config["system"],
                          "banks": config["bank_seeds"],
                          "centers_per_bank": config["geometry_centers_per_bank"],
                          "response_scales": config["response_scales"],
                          "allocation_directions_per_center": config["allocation_directions_per_center"],
                          "hutchinson_probes_per_center": config["hutchinson_probes_per_center"],
                          "source_present": [bool((root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP" /
                                                   config["system"] / str(seed) / "response_bank.npz").is_file())
                                             for seed in config["bank_seeds"]],
                          "output": str(out)}, indent=2))
        return
    results = [one_bank(workspace, root, config, seed, out)
               for seed in config["bank_seeds"]]
    summary = {"status": "PASS_THREE_TRAIN_ONLY_HEAT_MAINSTYLE_BANK_TARGETS",
               "banks": results, "config_sha256": sha(config_path),
               "test_used": False, "paper_faithful_result": False}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "bank_count": len(results),
                      "ranks": [r["rank"] for r in results]}, indent=2))


if __name__ == "__main__":
    main()
