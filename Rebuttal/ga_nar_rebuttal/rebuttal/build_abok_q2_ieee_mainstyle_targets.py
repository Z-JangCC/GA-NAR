"""Build IEEE rho/pi targets for independent v2 response banks."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.data.geometry import GeometryBanks, build_geometry_banks
from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)
from ganar.nrgd.local_descriptors import estimate_local_response_intensity
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2


SYSTEM = "ieee118_acpf"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def allocation_chunk(task: tuple) -> tuple[int, np.ndarray, np.ndarray]:
    start, centers, states, q_scale, z_scale, retained, projector, scale, banks = task
    system = make_system(SYSTEM)
    rank = int(round(float(np.trace(projector))))
    dim = projector.shape[0]
    allocation = np.full((len(centers), 2), np.nan)
    valid = np.zeros(len(centers), dtype=bool)
    complement = np.eye(dim) - projector
    for i, (q, z) in enumerate(zip(centers, states)):
        values = [[], []]
        for side, latent_bank, operator in ((0, banks.dominant_latent[i], projector),
                                            (1, banks.complement_latent[i], complement)):
            for latent in latent_bank:
                direction = operator @ latent
                direction /= np.linalg.norm(direction)
                scores, ok = response_scores_v2(
                    system, z, q, q_scale, z_scale, retained, direction,
                    scale, banks.hutchinson[i])
                if not ok:
                    break
                values[side].append(float(np.mean(scores)))
        if len(values[0]) == 4 and len(values[1]) == 4:
            allocation[i] = (rank * np.mean(values[0]),
                             (dim - rank) * np.mean(values[1]))
            valid[i] = np.isfinite(allocation[i]).all() and np.all(allocation[i] > 0)
    return start, allocation, valid


def one_bank(workspace: Path, root: Path, config: dict, bank_seed: int,
             output: Path) -> dict:
    dataset_path = workspace / config["geometry_dataset"]
    original_path = workspace / config["source_release"] / "data_store/processed" / SYSTEM / "dataset.npz"
    response_dir = root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP" / SYSTEM / str(bank_seed)
    response_path = response_dir / "response_bank.npz"
    response_manifest = json.loads((response_dir / "response_manifest.json").read_text())
    if (response_manifest["response_bank_sha256"] != sha(response_path) or
            response_manifest["dataset_sha256"] != sha(dataset_path) or
            not response_manifest["center_indices_train_only"]):
        raise ValueError(f"IEEE response-bank provenance differs: {bank_seed}")
    with np.load(dataset_path, allow_pickle=False) as dataset, np.load(original_path, allow_pickle=False) as original:
        q, z = dataset["q"], dataset["z"]
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        removed = dataset["removed_output_indices"].astype(int)
        fixed = dataset["fixed_output_values"]
        train, val, test = (dataset[name].astype(int) for name in ("train", "val", "test"))
        for key in ("q", "q_mean", "q_scale", "train", "val", "test"):
            if not np.array_equal(dataset[key], original[key]):
                raise ValueError(f"IEEE v2 and original model data differ in {key}")
    with np.load(response_path, allow_pickle=False) as saved:
        centers, states = saved["centers"], saved["states"]
        indices = saved["center_indices"].astype(int)
        scores, directions, hutch = saved["scores"], saved["directions"], saved["hutchinson"]
        valid = saved["valid"]
    n = config["geometry_centers_per_bank"]
    if (len(indices) != n or scores.shape != (n, 4, 8) or
            hutch.shape != (n, 8, q.shape[1]) or not valid.all() or
            not np.isfinite(scores).all() or not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices]) or
            not np.allclose(states[:, retained], z[indices], rtol=0, atol=1e-12) or
            not np.allclose(states[:, removed], fixed, rtol=0, atol=1e-12)):
        raise ValueError(f"IEEE response bank violates fixed train-only protocol: {bank_seed}")
    generated = build_geometry_banks(n, q.shape[1], namespace=f"E04_R_{SYSTEM}_{bank_seed}")
    if (not np.array_equal(generated.directions, directions) or
            not np.array_equal(generated.hutchinson, hutch)):
        raise ValueError(f"IEEE allocation RNG bank differs: {bank_seed}")
    selected = scores[:, 0]
    moment = np.einsum("nk,nki,nkj->ij", selected, directions, directions) / n
    projector, rank, _ = extract_dominant_response_subspace(project_response_operator(moment)[0])
    rho, normalizer = estimate_local_response_intensity(selected, q.shape[1])
    tasks = []
    for start in range(0, n, 32):
        stop = min(start + 32, n)
        subset = GeometryBanks(generated.directions[start:stop],
                               generated.hutchinson[start:stop],
                               generated.dominant_latent[start:stop],
                               generated.complement_latent[start:stop])
        tasks.append((start, centers[start:stop], states[start:stop],
                      q_scale, z_scale, retained, projector,
                      config["descriptor_scale"], subset))
    allocation = np.full((n, 2), np.nan)
    valid_allocation = np.zeros(n, dtype=bool)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["allocation_workers"]) as pool:
        futures = {pool.submit(allocation_chunk, task): task[0] for task in tasks}
        for future in as_completed(futures):
            start, values, valid_chunk = future.result()
            allocation[start:start + len(values)] = values
            valid_allocation[start:start + len(values)] = valid_chunk
    wall = time.perf_counter() - started
    if (not valid_allocation.all() or not np.isfinite(allocation).all() or
            not np.isfinite(rho).all() or np.any(allocation <= 0)):
        raise ValueError(f"IEEE allocation targets incomplete: {bank_seed}")
    pi = allocation / allocation.sum(axis=1, keepdims=True)
    bank_out = output / SYSTEM / str(bank_seed)
    if bank_out.exists() and any(bank_out.iterdir()):
        raise FileExistsError(f"target bank exists: {bank_out}")
    bank_out.mkdir(parents=True, exist_ok=True)
    target_path = bank_out / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        projector=projector, rho=rho, pi=pi,
                        raw_allocation=allocation, rho_normalizer=normalizer)
    result = {"system": SYSTEM, "bank_seed": bank_seed, "centers": n,
              "rank": rank, "allocation_wall_sec": wall,
              "response_scales": config["response_scales"],
              "descriptor_scale": config["descriptor_scale"],
              "response_directions_per_center": 8,
              "allocation_directions_per_center": 8,
              "hutchinson_probes_per_center": 8,
              "train_only": True, "test_used": False,
              "geometry_gate_certified": False,
              "geometry_output_dimension": 180, "model_output_dimension": 181,
              "source_sha256": {"geometry_dataset": sha(dataset_path),
                                "model_dataset": sha(original_path),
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
    if (config["protocol_id"] != "ABOK_Q2_IEEE_MAINSTYLE_BANK_TARGETS_V1" or
            config["system"] != SYSTEM or config["bank_seeds"] != [101, 202, 303] or
            config["geometry_centers_per_bank"] != 1024 or
            config["response_scales"] != [0.02, 0.01, 0.005, 0.0025] or
            config["allocation_workers"] != 16 or
            config["test_used_for_target_construction"] or config["paper_faithful_result"]):
        raise ValueError("IEEE main-style target protocol changed")
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    if args.dry_run:
        print(json.dumps({"status": "DRY_RUN", "bank_seeds": config["bank_seeds"],
                          "source_present": [bool((root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP" /
                                                   SYSTEM / str(seed) / "response_bank.npz").is_file())
                                             for seed in config["bank_seeds"]],
                          "out": str(out)}, indent=2))
        return
    results = [one_bank(workspace, root, config, seed, out)
               for seed in config["bank_seeds"]]
    summary = {"status": "PASS_THREE_TRAIN_ONLY_IEEE_MAINSTYLE_TARGETS",
               "banks": results, "config_sha256": sha(config_path),
               "test_used": False, "paper_faithful_result": False}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"status": summary["status"], "bank_count": len(results),
                      "ranks": [row["rank"] for row in results]}, indent=2))


if __name__ == "__main__":
    main()
