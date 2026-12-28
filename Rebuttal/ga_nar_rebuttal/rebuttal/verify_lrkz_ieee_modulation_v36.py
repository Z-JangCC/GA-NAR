"""Verify all 54 scale-0.1 IEEE models before new external evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from rebuttal.launch_lrkz_ieee_modulation_v36 import reusable
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, VARIANTS, BUDGET, V34_BUDGET


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_modulation_scale_v36.json"
    output = root / "rebuttal_runs/LRKZ_IEEE_MODULATION_TRAIN_V36"
    launch_path = output / "launch_summary.json"
    config, launch = (json.loads(path.read_text()) for path in (config_path, launch_path))
    source_config_path = root / config["source_training_protocol"]
    source_config = json.loads(source_config_path.read_text())
    code_path = root / "rebuttal/run_lrkz_ieee_modulation_v36.py"
    if (config["activations"] != ACTIVATIONS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or config["training"] != BUDGET or
            source_config["training"] != V34_BUDGET or
            launch["expected_jobs"] != 54 or launch["finished_jobs"] != 54 or
            launch["passed_processes"] != 54 or launch["failed_processes"] != 0 or
            launch["config_sha256"] != sha(config_path) or
            launch["training_code_sha256"] != sha(code_path) or
            launch["test_used_for_selection"]):
        raise ValueError("V36 matrix, budget or source changed")
    sources = {"source_training_protocol": sha(source_config_path),
               "dataset": sha(root / config["dataset"]),
               "targets": sha(root / config["source_targets"]),
               "target_summary": sha(root / config["source_target_summary"]),
               "target_verification": sha(root / config["source_target_verification"]),
               "gate_verification": sha(root / config["source_gate_verification"])}
    rows = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in config["seeds"]:
                folder = output / activation / variant / str(seed)
                if not reusable(folder, root, config_path, code_path):
                    raise ValueError(f"V36 checkpoint invalid: {folder}")
                metric = json.loads((folder / "metrics.json").read_text())
                checkpoint = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
                if ((metric["activation"], metric["variant"], metric["seed"]) !=
                        (activation, variant, seed) or
                        (checkpoint["activation"], checkpoint["variant"], checkpoint["seed"]) !=
                        (activation, variant, seed) or
                        any(metric["source_hashes"][key] != value for key, value in sources.items()) or
                        metric["geometry_center_count"] != 1024 or
                        metric["best_epoch"] < 0 or metric["best_epoch"] >= BUDGET["epochs"] or
                        metric["test_used_for_selection_or_training"] or
                        metric["test_evaluation_started"] or
                        not metric["revised_source_gate_pass"] or
                        metric["original_appendix_j_certified"] or
                        any(value <= 0 for value in metric["first_gradient_norms"].values())):
                    raise ValueError(f"V36 source, identity or gradient invalid: {folder}")
                rows.append({"activation": activation, "variant": variant, "seed": seed,
                             "best_epoch": metric["best_epoch"],
                             "trainable_parameters": metric["trainable_parameters"],
                             "checkpoint_sha256": sha(folder / "checkpoint.pt")})
    if len(rows) != 54:
        raise ValueError("V36 coverage incomplete")
    for activation in ACTIVATIONS:
        for seed in config["seeds"]:
            part = [row for row in rows if row["activation"] == activation and row["seed"] == seed]
            if len(part) != 3 or len({row["trainable_parameters"] for row in part}) != 1:
                raise ValueError(f"V36 three-arm capacity mismatch: {activation}/{seed}")
    return {"status": "PASS_LRKZ_V36_54_ACTIVE_IEEE_SCALE_POINT_ONE_CHECKPOINTS",
            "jobs": len(rows), "activations": 6, "seeds": 3,
            "capacity_matched_within_activation_seed": True,
            "all_controller_gradients_positive": True,
            "test_used_for_training_or_selection": False,
            "revised_source_gate_pass": True,
            "original_appendix_j_certified": False,
            "rows": rows,
            "source_hashes": {"config": sha(config_path), "source_config": sha(source_config_path),
                              "launch": sha(launch_path), "training_code": sha(code_path),
                              "verification_code": sha(Path(__file__))}}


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
