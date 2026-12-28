"""Generate new real-solver inputs and exact geometry targets after V26 freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.build_lrkz_h7_revised_targets_v21 import one_center


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_V27_NEW_EXTERNAL_DESCRIPTOR_CONFIRMATION" or
            config["status"] != "LOCKED_AFTER_V26_CONTROLLER_VALIDATION_BEFORE_V27_LABELS" or
            config["systems"] != ["kuramoto64", "nonlinear_heat_fem"] or
            config["count_per_system"] != 512 or config["scale"] != .02 or
            config["solver_workers"] != 8 or config["trace_workers"] != 32 or
            not config["models_frozen_before_label_generation"] or
            config["selection_from_external_results"] or config["appendix_j_certified"]):
        raise ValueError("V27 confirmation protocol changed")
    if (output / "summary.json").exists():
        raise FileExistsError("V27 confirmation is already finalized")
    controller_check_path = root / "audits/lrkz_v26_controller_validation_verification.json"
    controller_check = json.loads(controller_check_path.read_text())
    if (controller_check["status"] != "PASS_LRKZ_V26_SIX_CONTROLLER_VALIDATION_REPLAYS" or
            controller_check["models"] != 6 or controller_check["external_test_used_for_selection"]):
        raise ValueError("V26 controller checkpoints not frozen")
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for system in config["systems"]:
        folder = output / system
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"V27 system output already exists: {folder}")
        physical = make_system(system)
        rng = np.random.default_rng(config["sampler_seed_by_system"][system])
        count = config["count_per_system"]
        if system == "kuramoto64":
            z = rng.uniform(-.3, .3, (count, physical.state_dimension))
            q = np.asarray([physical.parameter_from_state(state) for state in z])
        else:
            q = rng.uniform(-1, 1, (count, physical.parameter_dimension))
            with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
                z = np.concatenate(list(pool.map(_generate_chunk,
                    [(system, part) for part in np.array_split(q, config["solver_workers"])])))
        residuals = np.asarray([
            np.linalg.norm(physical.residual(state, parameter)) /
            math.sqrt(physical.state_dimension)
            for state, parameter in zip(z, q)])
        if z.shape != (count, physical.state_dimension) or residuals.max() > config["physical_residual_max"]:
            raise ValueError(f"V27 physical solutions invalid: {system}")
        dataset_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
        old_path = root / "rebuttal_runs/LRKZ_H7_REVISED_TARGETS_V21" / system / "targets.npz"
        with np.load(dataset_path, allow_pickle=False) as dataset:
            old_q, q_scale, z_scale = dataset["q"], dataset["q_scale"], dataset["z_scale"]
        with np.load(old_path, allow_pickle=False) as old:
            projector = old["projectors"][0]
            normalizer = float(old["scores"][0].sum(axis=1).mean())
        prior_paths = [workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz",
                       root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22" / system / "labels.npz",
                       root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24" / system / "labels.npz"]
        new_rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(new_rows)) != len(new_rows):
            raise ValueError("V27 duplicate input rows")
        overlap = {}
        for path in prior_paths:
            with np.load(path, allow_pickle=False) as previous:
                old_rows = {row.tobytes() for row in np.ascontiguousarray(previous["q"])}
            count_overlap = sum(row in old_rows for row in new_rows)
            if count_overlap:
                raise ValueError(f"V27 overlaps earlier inputs: {path}")
            overlap[str(path)] = {"count": count_overlap, "sha256": sha(path)}
        eigenvalues, eigenvectors = np.linalg.eigh(projector)
        rank = int(round(np.trace(projector)))
        basis = np.concatenate((eigenvectors[:, eigenvalues > .5].T,
                                eigenvectors[:, eigenvalues <= .5].T))
        tasks = [(system, i, q[i], z[i], q_scale, z_scale, [basis], config["scale"])
                 for i in range(count)]
        scores = np.full((count, q.shape[1]), np.nan)
        trace_residuals = np.full(count, np.nan)
        started = time.perf_counter()
        with ProcessPoolExecutor(max_workers=config["trace_workers"]) as pool:
            futures = [pool.submit(one_center, task) for task in tasks]
            done = 0
            for future in as_completed(futures):
                index, values, residual = future.result()
                scores[index], trace_residuals[index] = values[0], residual
                done += 1
                if done % 128 == 0:
                    print(f"V27 {system} {done}/{count}", flush=True)
        if not np.isfinite(scores).all() or trace_residuals.max() > config["physical_residual_max"]:
            raise ValueError("V27 physical trace bank incomplete")
        total = scores.sum(axis=1)
        rho = total / (total + normalizer)
        pi = np.stack((scores[:, :rank].sum(axis=1) / total,
                       scores[:, rank:].sum(axis=1) / total), axis=1)
        folder.mkdir(parents=True)
        target_path = folder / "targets.npz"
        np.savez_compressed(target_path, q=q, z=z, scores=scores, rho=rho, pi=pi,
                            projector=projector, rho_normalizer=np.asarray(normalizer),
                            center_residuals=trace_residuals)
        reports.append({"system": system, "count": count, "rank": rank,
                        "max_physical_residual": float(trace_residuals.max()),
                        "rho_target_sd": float(np.std(rho, ddof=1)),
                        "pi_dominant_sd": float(np.std(pi[:, 0], ddof=1)),
                        "wall_sec": time.perf_counter() - started,
                        "prior_overlap": overlap,
                        "source_dataset_sha256": sha(dataset_path),
                        "old_target_sha256": sha(old_path),
                        "new_target_sha256": sha(target_path)})
    report = {"status": "LRKZ_V27_NEW_EXTERNAL_GEOMETRY_TARGETS_GENERATED_UNEVALUATED",
              "systems": reports, "config_sha256": sha(config_path),
              "controller_verification_sha256": sha(controller_check_path),
              "generator_code_sha256": sha(Path(__file__)),
              "models_frozen_before_label_generation": True,
              "model_evaluation_started": False,
              "appendix_j_certified": False,
              "claim_boundary": "New external physical inputs and exact-trace targets are disjoint from original, V22 and V24 inputs; V26 controller models were frozen before generation. Results remain revised-method diagnostics, not submitted Appendix J certification."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "systems": len(report["systems"])}, indent=2))


if __name__ == "__main__":
    main()
