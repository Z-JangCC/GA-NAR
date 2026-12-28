"""Recompute physical residuals for the exploratory E04-R predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.systems import make_system


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
BANK_SEEDS = (101, 202, 303)
TRAIN_SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_raw(workspace: Path, system: str) -> tuple[dict[str, np.ndarray], Path]:
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    if system == "ieee118_acpf":
        path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    else:
        path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
    with np.load(path, allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    return raw, path


def residual_one(task: tuple[str, int, int, str, str]) -> dict:
    workspace, system, bank_seed, train_seed, run_path = task
    workspace_path = Path(workspace)
    raw, dataset_path = load_raw(workspace_path, system)
    pred_path = Path(run_path) / "predictions_test.npz"
    with np.load(pred_path, allow_pickle=False) as vectors:
        prediction = np.asarray(vectors["physical_prediction"], dtype=np.float64)
        target = np.asarray(vectors["physical_target"], dtype=np.float64)
        test_index = vectors["test_index"].astype(int)
    q = raw["q"][test_index]
    if system == "ieee118_acpf":
        full_prediction = np.empty((len(prediction), int(raw["original_output_dimension"])), dtype=np.float64)
        full_target = np.empty_like(full_prediction)
        retained = raw["retained_output_indices"].astype(int)
        removed = raw["removed_output_indices"].astype(int)
        full_prediction[:, retained], full_target[:, retained] = prediction, target
        full_prediction[:, removed] = raw["fixed_output_values"]
        full_target[:, removed] = raw["fixed_output_values"]
        prediction, target = full_prediction, full_target
    system_impl = make_system(system)
    residual_pred = []
    residual_target = []
    for pred, truth, qq in zip(prediction, target, q):
        residual_pred.append(float(np.linalg.norm(system_impl.residual(pred, qq)) /
                                  math.sqrt(system_impl.state_dimension)))
        residual_target.append(float(np.linalg.norm(system_impl.residual(truth, qq)) /
                                   math.sqrt(system_impl.state_dimension)))
    result = {"system": system, "bank_seed": bank_seed, "train_seed": train_seed,
              "test_count": len(prediction),
              "prediction_residual_mean": float(np.mean(residual_pred)),
              "prediction_residual_sample_sd": float(np.std(residual_pred, ddof=1)),
              "prediction_residual_max": float(np.max(residual_pred)),
              "target_residual_mean": float(np.mean(residual_target)),
              "dataset_sha256": sha(dataset_path),
              "prediction_sha256": sha(pred_path)}
    (Path(run_path) / "residual.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def audit(workspace: Path, root: Path, output: Path, workers: int) -> dict:
    workspace, root, output = workspace.resolve(), root.resolve(), output.resolve()
    tasks = []
    for system in SYSTEMS:
        for bank_seed in BANK_SEEDS:
            for train_seed in TRAIN_SEEDS:
                run_path = root / system / str(bank_seed) / str(train_seed)
                tasks.append((str(workspace), system, bank_seed, train_seed, str(run_path)))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(residual_one, task) for task in tasks]
        for future in as_completed(futures):
            rows.append(future.result())
    rows.sort(key=lambda row: (row["system"], row["bank_seed"], row["train_seed"]))
    report = {"status": "PASS_27_EXPLORATORY_E04_R_PHYSICAL_RESIDUALS_NOT_PAPER_CLAIM",
              "rows": len(rows), "systems": list(SYSTEMS),
              "bank_seeds": list(BANK_SEEDS), "train_seeds": list(TRAIN_SEEDS),
              "physical_residual_result": True, "paper_faithful_result": False,
              "test_used_for_selection": False,
              "claim_boundary": "Residuals are independent post-training evaluations of exploratory candidate predictions; no threshold, test selection or paper-faithful claim.",
              "rows_data": rows}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "rows": len(rows)}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    audit(args.workspace, args.root, args.out, args.workers)


if __name__ == "__main__":
    main()
