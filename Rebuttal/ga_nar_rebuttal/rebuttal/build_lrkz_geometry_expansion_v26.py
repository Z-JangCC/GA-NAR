"""Build additional train-only exact-trace targets for P2/P3 without changing P."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_h7_revised_targets_v21 import one_center


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(workspace: Path, root: Path, config_path: Path, output: Path, system: str) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_Q2_TRAIN_ONLY_EXACT_TRACE_EXPANSION_V26" or
            config["status"] != "LOCKED_BEFORE_EXPANDED_TARGETS" or
            system not in config["systems"] or config["systems"] != ["kuramoto64", "nonlinear_heat_fem"] or
            config["new_centers_per_system"] != 2048 or config["scale"] != .02 or
            config["workers"] != 32 or not config["exclude_existing_v21_centers"] or
            config["test_data_used_for_selection_or_targets"] or config["appendix_j_certified"]):
        raise ValueError("V26 expanded geometry protocol changed")
    if (output / "summary.json").is_file():
        raise FileExistsError("V26 output already finalized")
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store"
    dataset_path = release / "processed" / system / "dataset.npz"
    old_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
    old_summary_path = old_path.with_name("summary.json")
    old_summary = json.loads(old_summary_path.read_text())
    if (old_summary["status"] != "LRKZ_H7_V21_REAL_EXACT_TRACE_TARGETS_EXPLORATORY" or
            old_summary["source_hashes"]["targets"] != sha(old_path) or
            old_summary["test_data_used"]):
        raise ValueError("V21 exact-trace source not verified")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q_scale, z_scale = data["q_scale"], data["z_scale"]
    with np.load(old_path, allow_pickle=False) as old:
        old_centers = old["centers"]
        projector = old["projectors"][0]
        old_total = old["scores"][0].sum(axis=1)
    train_map = {row.tobytes(): int(index) for index, row in zip(
        train, np.ascontiguousarray(q[train]))}
    old_ids = {train_map.get(row.tobytes(), -1) for row in np.ascontiguousarray(old_centers)}
    if -1 in old_ids or len(old_ids) != len(old_centers):
        raise ValueError("old V21 centers are not unique train samples")
    eligible = np.asarray(sorted(set(map(int, train)) - old_ids), dtype=int)
    seed = int.from_bytes(hashlib.sha256(f'{config["selection_namespace"]}|{system}'.encode()).digest()[:8], "little")
    selected = np.random.default_rng(seed).permutation(eligible)[:config["new_centers_per_system"]]
    if (len(np.unique(selected)) != len(selected) or
            np.intersect1d(selected, val).size or np.intersect1d(selected, test).size or
            any(int(index) in old_ids for index in selected)):
        raise ValueError("new V26 geometry centers are not disjoint train samples")
    eigenvalues, eigenvectors = np.linalg.eigh(projector)
    rank = int(round(np.trace(projector)))
    basis = np.concatenate((eigenvectors[:, eigenvalues > .5].T,
                            eigenvectors[:, eigenvalues <= .5].T))
    tasks = [(system, i, q[index], z[index], q_scale, z_scale, [basis], config["scale"])
             for i, index in enumerate(selected)]
    scores = np.full((len(selected), q.shape[1]), np.nan)
    residuals = np.full(len(selected), np.nan)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(one_center, task) for task in tasks]
        done = 0
        for future in as_completed(futures):
            index, values, residual = future.result()
            scores[index] = values[0]
            residuals[index] = residual
            done += 1
            if done % 256 == 0:
                print(f"V26 {system} {done}/{len(selected)}", flush=True)
    if not np.isfinite(scores).all() or (scores < 0).any() or residuals.max() > 1e-8:
        raise ValueError("V26 exact-trace targets invalid")
    total = scores.sum(axis=1)
    normalizer = float(old_total.mean())
    rho = total / (total + normalizer)
    pi = np.stack((scores[:, :rank].sum(axis=1) / total,
                   scores[:, rank:].sum(axis=1) / total), axis=1)
    output.mkdir(parents=True, exist_ok=True)
    bank_path = output / "targets.npz"
    np.savez_compressed(bank_path, center_indices=selected, centers=q[selected],
                        projector=projector, scores=scores,
                        rho=rho, pi=pi, center_residuals=residuals,
                        rho_normalizer=np.asarray(normalizer))
    report = {"status": "LRKZ_V26_EXPANDED_TRAIN_ONLY_EXACT_TRACE_TARGETS",
              "system": system, "new_centers": len(selected), "old_centers": len(old_centers),
              "rank": rank, "scale": config["scale"],
              "rho_target_sd": float(np.std(rho, ddof=1)),
              "pi_dominant_sd": float(np.std(pi[:, 0], ddof=1)),
              "max_center_physical_residual": float(residuals.max()),
              "wall_sec": time.perf_counter() - started,
              "test_data_used": False, "appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                                "old_target": sha(old_path),
                                "old_summary": sha(old_summary_path),
                                "new_target": sha(bank_path), "code": sha(Path(__file__))},
              "claim_boundary": "Additional physical target labels use only original training indices, frozen projector, frozen rho normalization and the same scale. V25 outcomes motivated this exploratory expansion; a new independent holdout is required for any developed model claim."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", choices=("kuramoto64", "nonlinear_heat_fem"), required=True)
    args = parser.parse_args()
    result = run(args.workspace.resolve(), args.root.resolve(), args.config.resolve(),
                 args.out.resolve(), args.system)
    print(json.dumps({key: result[key] for key in
                      ("status", "system", "new_centers", "rho_target_sd",
                       "pi_dominant_sd")}, indent=2))


if __name__ == "__main__":
    main()
