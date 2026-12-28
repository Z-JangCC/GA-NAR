"""Independently check training-size solver-label costs and model timing context."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np

from ganar.systems import make_system


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(workspace: Path, output: Path) -> dict:
    workspace, output = workspace.resolve(), output.resolve()
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    heat_config_path = root / "configs/abok_q3_heat_base_label_cost_v1.json"
    config = json.loads(heat_config_path.read_text())
    heat_dir = workspace / config["output"]
    heat_summary_path = heat_dir / "summary.json"
    heat_labels_path = heat_dir / "labels.npz"
    heat_summary = json.loads(heat_summary_path.read_text())
    with np.load(heat_labels_path, allow_pickle=False) as saved:
        q, z = saved["q"], saved["z"]
    expected_q = np.random.default_rng(config["sampler_seed"]).uniform(-1, 1, q.shape)
    if (heat_summary["status"] != "PASS_FRESH_HEAT_TRAIN_SIZE_LABEL_COST" or
            heat_summary["source_sha256"]["config"] != sha(heat_config_path) or
            heat_summary["source_sha256"]["labels"] != sha(heat_labels_path) or
            q.shape != (10000, 16) or z.shape != (10000, 529) or
            not np.array_equal(q, expected_q) or
            heat_summary["test_used_for_selection"] or heat_summary["model_training_used"]):
        raise ValueError("Heat training-size label cost source is invalid")
    heat_system = make_system("nonlinear_heat_fem")
    heat_residual = np.asarray([
        np.linalg.norm(heat_system.residual(state, parameter)) /
        math.sqrt(heat_system.state_dimension)
        for parameter, state in zip(q, z)])
    if (not np.isfinite(heat_residual).all() or heat_residual.max() > 1e-8 or
            not np.isclose(heat_residual.max(), heat_summary["max_physical_residual"],
                           rtol=1e-10, atol=1e-14) or
            any(heat_summary["split_and_pool_overlaps"].values())):
        raise ValueError("Heat training-size labels do not replay physically")
    ieee_quality_path = root / "audits/e05_ieee_cost_v2_quality.json"
    ieee_quality = json.loads(ieee_quality_path.read_text())
    if (ieee_quality["status"] != "E05_IEEE_V2_REAL_LABELS_QUALITY_VERIFIED" or
            ieee_quality["count"] != 20000 or
            ieee_quality["max_physical_residual"] > 1e-8 or
            any(ieee_quality["split_overlaps"].values())):
        raise ValueError("IEEE training-size label cost source is invalid")
    full_ieee_cost_path = (root / "rebuttal_runs/ABOK_Q3_IEEE_FULL_GEOMETRY_V1/"
                           "data_store/geometry/ieee118_acpf_v2/cost_summary.json")
    cost_ieee = json.loads(full_ieee_cost_path.read_text())
    if (cost_ieee["status"] != "PASS_FULL_FRESH_IEEE_V2_GEOMETRY_COST" or
            not cost_ieee["center_indices_match_reference"] or
            cost_ieee["max_projector_difference"] > 1e-9 or
            len(cost_ieee["stages"]) != 2 or
            any(stage["exit_code"] != 0 for stage in cost_ieee["stages"])):
        raise ValueError("full IEEE geometry timing is incomplete")
    cost_heat = json.loads((root / "audits/e05_heat_geometry_cost_verification.json").read_text())
    fair = json.loads((root / "audits/abok_q3_fair_warm_baseline.json").read_text())
    capacity = json.loads((root / "audits/abok_q3_capacity_extra_labels.json").read_text())
    by_fair = {row["system"]: row for row in fair["by_system"]}
    by_capacity = {row["system"]: row for row in capacity["by_system"]}
    rows = []
    for system, activation, n, label_wall, geometry_wall in (
            ("ieee118_acpf", "relu", 20000, ieee_quality["label_wall_sec"],
             cost_ieee["full_wall_sec"]),
            ("nonlinear_heat_fem", "softplus", 10000, heat_summary["wall_sec"],
             cost_heat["fresh_geometry_wall_sec"])):
        source = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/ganar_lw_independent/results" / system
        baseline_train = [json.loads((source / f"pm_{activation}" / str(seed) / "metrics.json").read_text())["wall_time"]
                          for seed in (0, 1, 2)]
        rows.append({
            "system": system,
            "base_training_labels": n,
            "fresh_base_label_generation_sec": label_wall,
            "fresh_geometry_construction_sec": geometry_wall,
            "geometry_over_base_label_time": geometry_wall / label_wall,
            "archived_pm_training_mean_sec": statistics.mean(baseline_train),
            "current_legacy_correction_training_mean_sec": (
                by_fair[system]["geometry_plus_training_sec"] - geometry_wall),
            "current_plain_extra_label_training_mean_sec": (
                by_fair[system]["labels_plus_training_sec"] -
                (ieee_quality["label_wall_sec"] if system == "ieee118_acpf" else
                 json.loads((root / "audits/e05_heat_equal_solver_label_quality.json").read_text())["label_wall_sec"])),
            "current_capacity_extra_label_training_mean_sec": (
                by_capacity[system]["labels_plus_training_sec"] -
                (ieee_quality["label_wall_sec"] if system == "ieee118_acpf" else
                 json.loads((root / "audits/e05_heat_equal_solver_label_quality.json").read_text())["label_wall_sec"])),
            "geometry_timing_protocol_matches_legacy_output": system != "ieee118_acpf",
        })
    result = {
        "status": "PASS_BASE_LABEL_GEOMETRY_TRAIN_COST_LEDGER",
        "rows": rows,
        "source_sha256": {"heat_config": sha(heat_config_path),
                          "heat_summary": sha(heat_summary_path),
                          "heat_labels": sha(heat_labels_path),
                          "ieee_quality": sha(ieee_quality_path),
                          "ieee_full_geometry_cost": sha(full_ieee_cost_path),
                          "code": sha(Path(__file__))},
        "scope": "Fresh same-distribution training-size label generation, fresh geometry construction, archived PM training and current incremental training are reported in separate timing columns. Historical original dataset generation clocks and identical hardware-load conditions are unavailable; do not combine them into a certified end-to-end stopwatch total."
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.workspace, args.out)
    print(json.dumps({"status": result["status"], "rows": result["rows"]}, indent=2))


if __name__ == "__main__":
    main()
