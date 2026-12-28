"""Generate fresh physical labels only after all V32 checkpoints are frozen."""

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
from rebuttal.run_lrkz_full18_v32 import SYSTEMS, VARIANTS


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
    if (config["protocol_id"] != "LRKZ_FULL18_REAL_SOLVER_HOLDOUT_V33" or
            config["status"] != "LOCKED_BEFORE_V33_LABEL_GENERATION" or
            config["systems"] != list(SYSTEMS) or config["count_per_system"] != 1000 or
            config["solver_workers"] != 8 or
            not config["models_frozen_before_holdout_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            not config["all_18_settings_and_seeds_reported"] or
            config["appendix_j_certified"] or config["paper_faithful_submitted_claim"]):
        raise ValueError("V33 holdout protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V33 holdout output already exists")
    model_root = root / config["model_source"]
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (launch["expected_jobs"] != 162 or launch["passed_processes"] != 162 or
            launch["failed_processes"] != 0 or launch["test_used_for_selection"] or
            launch["config_sha256"] != sha(root / config["training_protocol"])):
        raise ValueError("all V32 models must be frozen before V33 labels")
    output.mkdir(parents=True, exist_ok=True)
    reports = []
    for system in config["systems"]:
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
        started = time.perf_counter()
        if system == "kuramoto64":
            z = theta
        else:
            with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
                z = np.concatenate(list(pool.map(_generate_chunk,
                    [(system, part) for part in np.array_split(q, config["solver_workers"])])))
        label_wall_sec = time.perf_counter() - started
        residual = np.asarray([
            np.linalg.norm(physical.residual(state, parameter)) /
            math.sqrt(physical.state_dimension)
            for state, parameter in zip(z, q)])
        if (z.shape != (count, physical.state_dimension) or
                not np.isfinite(z).all() or not np.isfinite(residual).all() or
                residual.max() > config["physical_residual_max"]):
            raise ValueError(f"V33 real-solver labels invalid: {system}")
        source_path = source_dataset(workspace, root, system)
        with np.load(source_path, allow_pickle=False) as source:
            old_q = source["q"]
        new_rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        old_rows = {row.tobytes() for row in np.ascontiguousarray(old_q)}
        if len(set(new_rows)) != len(new_rows) or any(row in old_rows for row in new_rows):
            raise ValueError(f"V33 labels overlap source data: {system}")
        prior_roots = (
            "LRKZ_H7_INDEPENDENT_HOLDOUT_V22", "LRKZ_H7_INDEPENDENT_HOLDOUT_V24",
            "LRKZ_H7_SHUFFLED_HOLDOUT_V31", "LRKZ_V29_REAL_SOLVER_HOLDOUT",
        )
        prior = {}
        for name in prior_roots:
            path = root / "rebuttal_runs" / name / system / "labels.npz"
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as labels:
                prior_rows = {row.tobytes() for row in np.ascontiguousarray(labels["q"])}
            overlap = sum(row in prior_rows for row in new_rows)
            if overlap:
                raise ValueError(f"V33 overlaps prior holdout: {path}")
            prior[name] = {"source_sha256": sha(path), "overlap": overlap}
        folder = output / system
        folder.mkdir(parents=True)
        labels_path = folder / "labels.npz"
        np.savez_compressed(labels_path, q=q, z=z, physical_residuals=residual)
        reports.append({"system": system, "count": count,
                        "sampler_seed": config["sampler_seed_by_system"][system],
                        "input_overlap_original": 0, "prior_holdout_overlaps": prior,
                        "max_physical_label_residual": float(residual.max()),
                        "label_generation_wall_sec": label_wall_sec,
                        "dataset_sha256": sha(source_path),
                        "labels_sha256": sha(labels_path)})
        print(f"V33 labels complete: {system}, max residual={residual.max():.3g}", flush=True)
    report = {
        "status": "LRKZ_FULL18_V33_FRESH_REAL_SOLVER_LABELS_GENERATED_UNEVALUATED",
        "protocol_id": config["protocol_id"], "systems": reports,
        "config_sha256": sha(config_path), "launch_summary_sha256": sha(launch_path),
        "generator_code_sha256": sha(Path(__file__)),
        "models_frozen_before_holdout_generation": True,
        "model_evaluation_started": False, "appendix_j_certified": False,
        "claim_boundary": "Three fresh physical holdouts generated after all 162 active-GANR checkpoints were frozen; zero exact overlap with source and available prior holdouts. Labels are evaluation-only."
    }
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
