"""Build rank-matched random-projector and uniform-allocation Heat targets."""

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


SYSTEM = "nonlinear_heat_fem"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(workspace: Path, config_path: Path, output: Path, dry_run: bool) -> dict:
    workspace, config_path, output = (path.resolve() for path in
                                       (workspace, config_path, output))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q2_HEAT_PHYSICAL_ATTRIBUTION_V1" or
            config["bank_seeds"] != [101, 202, 303] or
            config["train_seeds"] != [0, 1, 2] or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["allocation_workers"] != 16 or
            config["test_used_for_selection"] or config["original_appendix_j_certified"]):
        raise ValueError("Heat attribution protocol changed")
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    release = workspace / config["source_release"]
    dataset_path = release / "data_store/processed" / SYSTEM / "dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        train, val, test = (data[name].astype(int) for name in ("train", "val", "test"))
    locked = []
    for bank in config["bank_seeds"]:
        source_path = root / config["source_target_root"] / str(bank) / "targets.npz"
        with np.load(source_path, allow_pickle=False) as target:
            indices, centers = target["center_indices"].astype(int), target["centers"]
            rho, projector = target["rho"], target["projector"]
            true_pi = target["pi"]
        rank = int(round(float(np.trace(projector))))
        if (len(indices) != config["geometry_centers"] or
                not np.isin(indices, train).all() or
                np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
                not np.array_equal(centers, q[indices]) or
                not np.allclose(projector @ projector, projector, atol=1e-8) or
                not np.isfinite(rho).all() or not np.isfinite(true_pi).all()):
            raise ValueError(f"Heat source bank invalid: {bank}")
        rng = np.random.default_rng(20261120 + bank)
        basis, _ = np.linalg.qr(rng.normal(size=projector.shape))
        random_projector = basis[:, :rank] @ basis[:, :rank].T
        locked.append((bank, source_path, indices, centers, rho, projector,
                       true_pi, rank, random_projector))
    if dry_run:
        return {"status": "ABOK_Q2_ATTRIBUTION_DRY_RUN",
                "jobs": 27, "bank_ranks": {str(x[0]): x[7] for x in locked},
                "source_sha256": {str(x[0]): sha(x[1]) for x in locked},
                "config_sha256": sha(config_path), "output": str(output)}
    if output.exists():
        raise FileExistsError(output)
    records = []
    for bank, source_path, indices, centers, rho, projector, true_pi, rank, random_projector in locked:
        generated = build_geometry_banks(len(indices), q.shape[1],
                                         namespace=f"E04_R_{SYSTEM}_{bank}")
        tasks = []
        for start in range(0, len(indices), 32):
            stop = min(start + 32, len(indices))
            subset = GeometryBanks(generated.directions[start:stop],
                                   generated.hutchinson[start:stop],
                                   generated.dominant_latent[start:stop],
                                   generated.complement_latent[start:stop])
            tasks.append((start, (SYSTEM, centers[start:stop], z[indices[start:stop]],
                                  q_scale, z_scale, random_projector,
                                  config["allocation_scale"], subset)))
        allocation = np.full((len(indices), 2), np.nan)
        valid = np.zeros(len(indices), dtype=bool)
        started = time.perf_counter()
        with ProcessPoolExecutor(max_workers=config["allocation_workers"]) as pool:
            futures = {pool.submit(_allocation_chunk, task): start for start, task in tasks}
            for future in as_completed(futures):
                start = futures[future]
                values, okay, _ = future.result()
                allocation[start:start + len(values)] = values
                valid[start:start + len(values)] = okay
        wall = time.perf_counter() - started
        if not valid.all() or not np.isfinite(allocation).all() or np.any(allocation <= 0):
            raise ValueError(f"Random projector allocation incomplete: {bank}")
        random_pi = allocation / allocation.sum(axis=1, keepdims=True)
        for variant, p, pi in (("physics_true", projector, true_pi),
                               ("projector_random", random_projector, random_pi),
                               ("allocation_uniform", projector,
                                np.broadcast_to(np.asarray(config["uniform_pi"]),
                                                true_pi.shape).copy())):
            folder = output / str(bank) / variant
            folder.mkdir(parents=True, exist_ok=False)
            target_path = folder / "targets.npz"
            np.savez_compressed(target_path, center_indices=indices, centers=centers,
                                projector=p, rho=rho, pi=pi)
            records.append({"bank_seed": bank, "variant": variant, "rank": rank,
                            "centers": len(indices), "random_allocation_wall_sec": wall if variant == "projector_random" else None,
                            "target_sha256": sha(target_path),
                            "source_target_sha256": sha(source_path)})
        print(f"attribution target bank {bank} complete", flush=True)
    report = {"status": "ABOK_Q2_ATTRIBUTION_TARGETS_COMPLETE",
              "protocol_id": config["protocol_id"], "banks": 3, "variants": 3,
              "records": records, "test_used": False,
              "source_sha256": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "code": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = run(args.workspace, args.config, args.out, args.dry_run)
    print(json.dumps(report if args.dry_run else
                     {"status": report["status"], "targets": len(report["records"])},
                     indent=2))


if __name__ == "__main__":
    main()
