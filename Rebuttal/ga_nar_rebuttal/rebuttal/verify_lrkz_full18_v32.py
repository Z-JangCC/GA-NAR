"""Verify all validation-only V32 checkpoints and matched-arm coverage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.launch_lrkz_full18_v32 import reusable
from rebuttal.run_lrkz_full18_v32 import SYSTEMS, VARIANTS, BUDGET
from rebuttal.run_lrkz_h7_revised_v23 import load_assets


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_full18_active_v32.json"
    output = root / "rebuttal_runs/LRKZ_FULL18_ACTIVE_TRAIN_V32"
    launch_path = output / "launch_summary.json"
    config = json.loads(config_path.read_text())
    launch = json.loads(launch_path.read_text())
    training_code = root / "rebuttal/run_lrkz_full18_v32.py"
    if (config["systems"] != SYSTEMS or config["variants"] != VARIANTS or
            config["training"] != BUDGET or config["seeds"] != [0, 1, 2] or
            launch["expected_jobs"] != 162 or launch["finished_jobs"] != 162 or
            launch["passed_processes"] != 162 or launch["failed_processes"] != 0 or
            launch["config_sha256"] != sha(config_path) or
            launch["training_code_sha256"] != sha(training_code)):
        raise ValueError("V32 matrix or source hashes invalid")
    workspace = root.parents[1]
    assets = {}
    for system in SYSTEMS:
        for seed in config["seeds"]:
            for variant in VARIANTS:
                arrays, dataset, centers, center_ids, rho, pi, projector, sources = load_assets(
                    workspace, root, config, system, variant, seed)
                assets[(system, variant, seed)] = {
                    "dataset": sha(dataset), "centers": centers,
                    "center_ids": center_ids, "rho": rho, "pi": pi,
                    "projector": projector, "sources": sources,
                    "train_count": len(arrays["train"]),
                    "val_count": len(arrays["val"]),
                }
            physical = assets[(system, "physics_true", seed)]
            random = assets[(system, "projector_random", seed)]
            uniform = assets[(system, "allocation_uniform", seed)]
            rank = int(round(float(np.trace(physical["projector"]))))
            if (any(item["dataset"] != physical["dataset"] or
                    not np.array_equal(item["centers"], physical["centers"]) or
                    not np.array_equal(item["center_ids"], physical["center_ids"]) or
                    not np.array_equal(item["rho"], physical["rho"])
                    for item in (random, uniform)) or
                    int(round(float(np.trace(random["projector"])))) != rank or
                    not np.array_equal(uniform["projector"], physical["projector"]) or
                    np.array_equal(random["projector"], physical["projector"]) or
                    not np.allclose(uniform["pi"], .5, rtol=0, atol=1e-12)):
                raise ValueError(f"V32 Q4 matched assets failed: {system}/{seed}")
    rows = []
    for system, activations in SYSTEMS.items():
        for activation in activations:
            for variant in VARIANTS:
                for seed in config["seeds"]:
                    folder = output / system / activation / variant / str(seed)
                    if not reusable(folder, root, config_path, training_code):
                        raise ValueError(f"V32 checkpoint not reusable: {folder}")
                    metric = json.loads((folder / "metrics.json").read_text())
                    checkpoint = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
                    asset = assets[(system, variant, seed)]
                    if (metric["source_hashes"]["dataset"] != asset["dataset"] or
                            any(metric["source_hashes"][key] != value
                                for key, value in asset["sources"].items()) or
                            metric["train_count"] != asset["train_count"] or
                            metric["val_count"] != asset["val_count"]):
                        raise ValueError(f"V32 data or geometry source changed: {folder}")
                    if (metric["system"], metric["activation"], metric["variant"], metric["seed"]) != (
                            system, activation, variant, seed):
                        raise ValueError(f"V32 metric identity mismatch: {folder}")
                    if (checkpoint["system"], checkpoint["activation"], checkpoint["variant"], checkpoint["seed"]) != (
                            system, activation, variant, seed):
                        raise ValueError(f"V32 checkpoint identity mismatch: {folder}")
                    if (metric["geometry_center_count"] != config["center_count"][system] or
                            metric["best_epoch"] < 0 or metric["best_epoch"] >= BUDGET["epochs"] or
                            metric["test_used_for_selection_or_training"] or
                            metric["test_evaluation_started"] or
                            metric["appendix_j_certified"] or
                            any(value <= 0 for value in metric["first_gradient_norms"].values())):
                        raise ValueError(f"V32 inactive path or test access: {folder}")
                    rows.append({"system": system, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "best_epoch": metric["best_epoch"],
                                 "trainable_parameters": metric["trainable_parameters"],
                                 "checkpoint_sha256": sha(folder / "checkpoint.pt")})
    if len(rows) != 162 or len({(r["system"], r["activation"], r["variant"], r["seed"])
                                for r in rows}) != 162:
        raise ValueError("V32 unique coverage incomplete")
    for system, activations in SYSTEMS.items():
        for activation in activations:
            for seed in config["seeds"]:
                parts = [r for r in rows if (r["system"], r["activation"], r["seed"]) ==
                         (system, activation, seed)]
                if len(parts) != 3 or len({r["trainable_parameters"] for r in parts}) != 1:
                    raise ValueError(f"V32 matched capacity failed: {system}/{activation}/{seed}")
    return {
        "status": "PASS_LRKZ_FULL18_V32_162_VALIDATION_ONLY_ACTIVE_CHECKPOINTS",
        "jobs": len(rows), "settings": 18, "seeds": 3,
        "capacity_matched_within_each_setting_seed": True,
        "geometry_centers_and_rho_matched_within_each_system_seed": True,
        "uniform_pi_uses_physical_projector": True,
        "random_projector_rank_matched": True,
        "all_control_head_gradients_positive": True,
        "test_used_for_selection_or_training": False,
        "appendix_j_certified": False,
        "rows": rows,
        "source_hashes": {"config": sha(config_path), "launch_summary": sha(launch_path),
                          "training_code": sha(training_code),
                          "verification_code": sha(Path(__file__))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "jobs": result["jobs"]}, indent=2))


if __name__ == "__main__":
    main()
