"""Generate untouched real-physics holdout labels for frozen V23 models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_dataset(workspace: Path, root: Path, system: str) -> Path:
    return (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
            if system == "ieee118_acpf" else
            workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz")


def generate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_H7_REAL_SOLVER_HOLDOUT_V24" or
            config["status"] != "LOCKED_BEFORE_V24_HOLDOUT_LABELS" or
            config["systems"] != ["ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"] or
            config["count_per_system"] != 1000 or config["solver_workers"] != 8 or
            not config["models_frozen_before_holdout_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            config["appendix_j_certified"] or config["paper_faithful_submitted_claim"]):
        raise ValueError("V24 holdout protocol changed")
    if (output / "summary.json").exists():
        raise FileExistsError("V24 holdout is already finalized")
    model_root = root / config["model_source"]
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if launch["passed_processes"] != 63 or launch["failed_processes"] != 0:
        raise ValueError("V23 models were not frozen before V24 holdout")
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for system in config["systems"]:
        folder = output / system
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(f"V24 system output exists: {folder}")
        physical = make_system(system)
        rng = np.random.default_rng(config["sampler_seed_by_system"][system])
        count = config["count_per_system"]
        if system == "ieee118_acpf":
            scale = rng.uniform(.85, 1.15, (count, 1))
            eps = rng.uniform(-.05, .05, (count, physical.parameter_dimension))
            q = scale * (1 + eps)
        elif system == "kuramoto64":
            theta = rng.uniform(-.3, .3, (count, physical.state_dimension))
            q = np.asarray([physical.parameter_from_state(state) for state in theta])
        else:
            q = rng.uniform(-1, 1, (count, physical.parameter_dimension))
        start = time.perf_counter()
        if system == "kuramoto64":
            z = theta
        else:
            with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
                z = np.concatenate(list(pool.map(_generate_chunk,
                    [(system, part) for part in np.array_split(q, config["solver_workers"])])))
        generation_wall = time.perf_counter() - start
        residual = np.asarray([
            np.linalg.norm(physical.residual(state, parameter)) /
            math.sqrt(physical.state_dimension)
            for state, parameter in zip(z, q)])
        if (z.shape != (count, physical.state_dimension) or
                not np.isfinite(z).all() or not np.isfinite(residual).all() or
                residual.max() > config["physical_residual_max"]):
            raise ValueError(f"V24 real-solver labels invalid: {system}")
        dataset_path = source_dataset(workspace, root, system)
        with np.load(dataset_path, allow_pickle=False) as source:
            old_q = source["q"]
        old_rows = {row.tobytes() for row in np.ascontiguousarray(old_q)}
        new_rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        overlap = sum(row in old_rows for row in new_rows)
        if overlap or len(set(new_rows)) != len(new_rows):
            raise ValueError(f"V24 holdout overlaps original dataset: {system}")
        prior_pools = [root / "rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22" / system / "labels.npz"]
        if system == "ieee118_acpf":
            prior_pools.append(root / "rebuttal_runs/G1_REVISED_HOLDOUT_V10/labels.npz")
        prior_overlaps = {}
        for prior_path in prior_pools:
            if not prior_path.is_file():
                raise FileNotFoundError(f"V24 prior holdout missing: {prior_path}")
            with np.load(prior_path, allow_pickle=False) as prior:
                prior_rows = {row.tobytes() for row in np.ascontiguousarray(prior["q"])}
            count_overlap = sum(row in prior_rows for row in new_rows)
            if count_overlap:
                raise ValueError(f"V24 holdout overlaps prior external pool: {prior_path}")
            prior_overlaps[str(prior_path)] = {"overlap": count_overlap,
                                               "source_sha256": sha(prior_path)}
        folder.mkdir(parents=True)
        labels = folder / "labels.npz"
        np.savez_compressed(labels, q=q, z=z, physical_residuals=residual)
        reports.append({"system": system, "count": count,
                        "sampler_seed": config["sampler_seed_by_system"][system],
                        "input_overlap_original": overlap,
                        "prior_holdout_overlaps": prior_overlaps,
                        "max_physical_label_residual": float(residual.max()),
                        "label_generation_wall_sec": generation_wall,
                        "dataset_sha256": sha(dataset_path), "labels_sha256": sha(labels)})
        print(f"V24 labels complete: {system}, max residual={residual.max():.3g}", flush=True)
    report = {"status": "LRKZ_H7_V24_NEW_REAL_SOLVER_HOLDOUT_GENERATED_UNEVALUATED",
              "protocol_id": config["protocol_id"], "systems": reports,
              "config_sha256": sha(config_path), "launch_summary_sha256": sha(launch_path),
              "generator_code_sha256": sha(Path(__file__)),
              "models_frozen_before_holdout_generation": True,
              "model_evaluation_started": False,
              "appendix_j_certified": False,
              "claim_boundary": "Fresh real-solver inputs with zero exact overlap against the original supervised datasets. Model weights were frozen beforehand; these labels are evaluation-only."}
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
