"""Verify all 54 Kuramoto rank-1 control checkpoints before holdout generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from rebuttal.build_lrkz_kuramoto_revised_targets_v53 import sha
from rebuttal.launch_lrkz_kuramoto_revised_v53 import reusable
from rebuttal.run_lrkz_kuramoto_revised_v53 import ACTIVATIONS, VARIANTS, BUDGET


def verify(workspace: Path, root: Path) -> dict:
    config_path = root / "configs/lrkz_kuramoto_revised_controls_v53.json"
    target_path = root / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_TARGETS_V53/targets.npz"
    target_summary_path = target_path.with_name("summary.json")
    target_verify_path = root / "audits/lrkz_kuramoto_revised_targets_v53_verification.json"
    model_root = root / "rebuttal_runs/LRKZ_KURAMOTO_REVISED_TRAIN_V53"
    launch_path = model_root / "launch_summary.json"
    code_path = root / "rebuttal/run_lrkz_kuramoto_revised_v53.py"
    config, launch, target_summary, target_verify = (
        json.loads(path.read_text()) for path in
        (config_path, launch_path, target_summary_path, target_verify_path))
    if (config["activations"] != ACTIVATIONS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or config["training"] != BUDGET or
            launch["expected_jobs"] != 54 or launch["finished_jobs"] != 54 or
            launch["passed_processes"] != 54 or launch["failed_processes"] != 0 or
            launch["config_sha256"] != sha(config_path) or
            launch["training_code_sha256"] != sha(code_path) or
            launch["test_used_for_selection"] or
            target_verify["status"] != "PASS_LRKZ_V53_KURAMOTO_MATCHED_PASSED_GATE_TARGETS" or
            target_verify["source_hashes"]["targets"] != sha(target_path) or
            target_summary["source_hashes"]["targets"] != sha(target_path)):
        raise ValueError("V53 source or launch integrity invalid")
    dataset_path = (workspace / config["source_release"] / "data_store/processed" /
                    config["system"] / "dataset.npz")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q = data["q"]
    with np.load(target_path, allow_pickle=False) as bank:
        indices, centers, projectors = (bank[key] for key in
                                        ("center_indices", "centers", "projectors"))
    if (len(indices) != 512 or not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices])):
        raise ValueError("V53 centers not train-only")
    rows = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in config["seeds"]:
                folder = model_root / activation / variant / str(seed)
                if not reusable(folder, root, config_path, code_path):
                    raise ValueError(f"V53 checkpoint fails hash reuse: {folder}")
                metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                metric = json.loads(metric_path.read_text())
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                if ((metric["activation"], metric["variant"], metric["seed"]) !=
                        (activation, variant, seed) or
                        (payload["activation"], payload["variant"], payload["seed"]) !=
                        (activation, variant, seed) or
                        metric["source_hashes"]["dataset"] != sha(dataset_path) or
                        metric["source_hashes"]["targets"] != sha(target_path) or
                        metric["source_hashes"]["target_summary"] != sha(target_summary_path) or
                        metric["source_hashes"]["target_verification"] != sha(target_verify_path) or
                        metric["geometry_center_count"] != 512 or
                        metric["best_epoch"] < 0 or metric["best_epoch"] >= BUDGET["epochs"] or
                        metric["test_used_for_training_or_selection"] or
                        metric["test_evaluation_started"] or
                        not metric["revised_source_numeric_gate_pass"] or
                        metric["original_appendix_j_certified"] or
                        any(value <= 0 for value in metric["first_gradient_norms"].values())):
                    raise ValueError(f"V53 run identity or active path invalid: {folder}")
                index = seed + 1 if variant == "projector_random" else 0
                if not np.allclose(payload["state_dict"]["projector"].numpy(),
                                   projectors[index], rtol=0, atol=1e-6):
                    raise ValueError(f"V53 projector mismatch: {folder}")
                rows.append({"activation": activation, "variant": variant, "seed": seed,
                             "best_epoch": metric["best_epoch"],
                             "trainable_parameters": metric["trainable_parameters"],
                             "checkpoint_sha256": sha(checkpoint_path)})
    if len(rows) != 54:
        raise ValueError("V53 model matrix incomplete")
    for activation in ACTIVATIONS:
        for seed in config["seeds"]:
            part = [row for row in rows if row["activation"] == activation and
                    row["seed"] == seed]
            if len(part) != 3 or len({row["trainable_parameters"] for row in part}) != 1:
                raise ValueError("V53 matched capacity differs")
    return {"status": "PASS_LRKZ_V53_54_ACTIVE_KURAMOTO_RANK1_CHECKPOINTS",
            "jobs": 54, "activations": 6, "seeds": 3,
            "capacity_matched_within_activation_seed": True,
            "all_controller_gradients_positive": True,
            "train_only_geometry_targets": True,
            "test_used_for_training_or_selection": False,
            "revised_source_numeric_gate_pass": True,
            "original_appendix_j_certified": False, "rows": rows,
            "source_hashes": {"config": sha(config_path), "launch": sha(launch_path),
                              "targets": sha(target_path), "dataset": sha(dataset_path),
                              "training_code": sha(code_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "jobs": result["jobs"]}, indent=2))


if __name__ == "__main__":
    main()
