"""Replay E06 checkpoints and evaluate both prediction and physical residual."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from ganar_lw_independent.data import load_independent_dataset
from ganar_lw_independent.run_one import build_model


SYSTEMS = (("ieee118_acpf", "relu"), ("kuramoto64", "relu"),
           ("nonlinear_heat_fem", "softplus"))
SEEDS = (0, 1, 2)
COHORTS = {
    "first_matrix_missing_warm": ("E06_EXPLORATORY_RELEASE_PROTOCOL", False),
    "h7_representative_paired_warm": ("E06_H7_REPRESENTATIVE_V2", True),
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def replay(workspace: Path, output: Path) -> dict:
    workspace, output = workspace.resolve(), output.resolve()
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    source = workspace / "GA_NAR_LW_CONTROLLED_ABLATION_RELEASE"
    first_source = workspace / "ganar_reproducibility"
    old_audit_path = root / "audits/e06_first_matrix_warm_start_audit.json"
    old_audit = json.loads(old_audit_path.read_text())
    if old_audit["status"] != "FIRST_E06_MATRIX_MISSING_PAIRED_WARM_START":
        raise ValueError("first E06 matrix has not been audited for warm starts")
    new_summary_path = root / "rebuttal_runs/E06_H7_REPRESENTATIVE_V2/summary.json"
    new_summary = json.loads(new_summary_path.read_text())
    if (new_summary["status"] != "E06_H7_REPRESENTATIVE_EXPLORATORY_NOT_PAPER_FAITHFUL" or
            new_summary["jobs"] != 27 or new_summary["failed"]):
        raise ValueError("paired-warm E06 matrix is incomplete")
    new_lookup = {(row["system"], row["method"], row["seed"]): row
                  for row in new_summary["rows"]}
    torch.set_num_threads(1)
    rows = []
    for system, planned_activation in SYSTEMS:
        data = load_independent_dataset(system, source)
        dataset_path = source / "data_store/processed" / system / "dataset.npz"
        raw = np.load(dataset_path, allow_pickle=False)
        q_test = raw["q"][data.test]
        z_mean, z_scale = raw["z_mean"], raw["z_scale"]
        system_impl = make_system(system)
        for cohort, (run_folder, warm_required) in COHORTS.items():
            activation = planned_activation if warm_required else "relu"
            for method in (f"pm_{activation}", f"generic_geometry_{activation}",
                           f"ganar_{activation}"):
                for seed in SEEDS:
                    run = root / "rebuttal_runs" / run_folder / "results" / system / method / str(seed)
                    metrics_path, checkpoint_path = run / "metrics.json", run / "checkpoint.pt"
                    metrics = json.loads(metrics_path.read_text())
                    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                    model = build_model(method, data)
                    model.load_state_dict(checkpoint["state_dict"], strict=True)
                    anchor_model = method.startswith(("generic_geometry_", "ganar_"))
                    if anchor_model:
                        model.anchor_only = True
                    model.double().eval()
                    with torch.no_grad():
                        prediction = model(torch.as_tensor(data.x[data.test], dtype=torch.float64)).numpy()
                    mse = float(np.mean((prediction - data.y[data.test]) ** 2))
                    if abs(mse - float(metrics["mse_std"])) > 1e-10:
                        raise ValueError(f"E06 MSE does not replay: {checkpoint_path}")
                    physical = prediction * z_scale + z_mean
                    residual = np.array([
                        np.linalg.norm(system_impl.residual(state, qq)) /
                        math.sqrt(system_impl.state_dimension)
                        for state, qq in zip(physical, q_test)])
                    if not np.isfinite(residual).all():
                        raise ValueError(f"E06 physical residual is nonfinite: {checkpoint_path}")
                    warm_match = None
                    warm_sha = None
                    if anchor_model:
                        warm_path = source / "ganar_lw_independent/results" / system / f"pm_{activation}" / str(seed) / "checkpoint.pt"
                        warm = torch.load(warm_path, map_location="cpu", weights_only=False)["state_dict"]
                        saved = checkpoint["state_dict"]
                        common = [key for key in warm if "anchor." + key in saved]
                        if not common:
                            raise ValueError(f"E06 anchor cannot be checked: {checkpoint_path}")
                        warm_match = all(torch.equal(saved["anchor." + key],
                                                     warm[key].to(saved["anchor." + key].dtype))
                                         for key in common)
                        warm_sha = sha(warm_path)
                        if warm_match != warm_required:
                            raise ValueError(f"E06 warm-start lineage differs: {checkpoint_path}")
                    if warm_required:
                        entry = new_lookup[(system, method, seed)]
                        if (entry["checkpoint_sha256"] != sha(checkpoint_path) or
                                entry["metrics_sha256"] != sha(metrics_path) or
                                entry["warm_checkpoint_sha256"] != sha(
                                    source / "ganar_lw_independent/results" / system / f"pm_{activation}" / str(seed) / "checkpoint.pt")):
                            raise ValueError(f"E06 launch manifest differs: {checkpoint_path}")
                    elif (first_source / "ganar_lw_independent/results" / system /
                          f"pm_{activation}" / str(seed) / "checkpoint.pt").exists():
                        raise ValueError("first E06 source unexpectedly gained a warm checkpoint")
                    rows.append({"cohort": cohort, "system": system, "activation": activation,
                                 "method": method, "seed": seed,
                                 "mse_std": mse,
                                 "residual_mean": float(np.mean(residual)),
                                 "residual_sample_sd": float(np.std(residual, ddof=1)),
                                 "trainable_parameters": int(metrics["parameter_count"]),
                                 "training_wall_sec": float(metrics["wall_time"]),
                                 "warm_anchor_matches_pm": warm_match,
                                 "warm_checkpoint_sha256": warm_sha,
                                 "metrics_sha256": sha(metrics_path),
                                 "checkpoint_sha256": sha(checkpoint_path)})
        raw.close()
    summaries, paired = [], []
    for cohort in COHORTS:
        for system, planned_activation in SYSTEMS:
            activation = planned_activation if COHORTS[cohort][1] else "relu"
            for method in (f"pm_{activation}", f"generic_geometry_{activation}",
                           f"ganar_{activation}"):
                group = [row for row in rows if (row["cohort"], row["system"], row["method"]) ==
                         (cohort, system, method)]
                summaries.append({"cohort": cohort, "system": system,
                                  "activation": activation, "method": method,
                                  "seed_count": len(group),
                                  "mse_mean": statistics.mean(row["mse_std"] for row in group),
                                  "mse_sample_sd": statistics.stdev(row["mse_std"] for row in group),
                                  "residual_mean": statistics.mean(row["residual_mean"] for row in group),
                                  "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in group),
                                  "trainable_parameters": sorted({row["trainable_parameters"] for row in group})})
            for seed in SEEDS:
                same = {row["method"]: row for row in rows if
                        (row["cohort"], row["system"], row["seed"]) == (cohort, system, seed)}
                full = same[f"ganar_{activation}"]
                for comparator in (f"pm_{activation}", f"generic_geometry_{activation}"):
                    other = same[comparator]
                    paired.append({"cohort": cohort, "system": system,
                                   "activation": activation, "seed": seed,
                                   "comparator": comparator,
                                   "ganar_minus_comparator_mse": full["mse_std"] - other["mse_std"],
                                   "ganar_minus_comparator_residual": full["residual_mean"] - other["residual_mean"]})
    report = {"status": "E06_TWO_MATRICES_MSE_AND_RESIDUAL_REPLAYED",
              "jobs": len(rows), "cohorts": list(COHORTS),
              "first_matrix_warm_start_valid": False,
              "h7_representative_warm_start_valid": True,
              "paper_faithful_result": False,
              "test_used_for_selection": False,
              "rows": rows, "summaries": summaries, "paired_differences": paired,
              "source_hashes": {"old_warm_audit": sha(old_audit_path),
                                "new_launcher_summary": sha(new_summary_path),
                                "model_builder": sha(source / "ganar_lw_independent/run_one.py"),
                                "code": sha(Path(__file__))},
              "scope": "Both E06 matrices have full MSE and physical residual replay. The first silently lacked paired PM anchors. The new matrix uses the intended three activation settings and exact seed-matched warm checkpoints, but retains legacy anchor-only paths and unmatched parameter counts."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = replay(args.workspace, args.out)
    print(json.dumps({"status": report["status"], "jobs": report["jobs"],
                      "summary_rows": len(report["summaries"]),
                      "paired_rows": len(report["paired_differences"])}, indent=2))


if __name__ == "__main__":
    main()
