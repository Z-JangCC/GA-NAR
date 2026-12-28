"""Generate new physical labels only after all V111 checkpoints freeze."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.generate_lrkz_equal_search_holdout_v66 import prior_holdouts
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths


def generate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    cfg = json.loads(config_path.read_text())
    train_path = root / cfg["source_training_protocol"]
    train_cfg = json.loads(train_path.read_text())
    prior_cfg = json.loads((root / train_cfg["source_training_protocol"]).read_text())
    source = json.loads((root / prior_cfg["source_training_data_protocol"]).read_text())
    model_root = root / cfg["source_model_root"]
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (cfg["protocol_id"] != "LRKZ_V112_MATCHED_RESIDUAL_SELECTION_FRESH_HOLDOUT" or
            cfg["status"] != "LOCKED_BEFORE_V111_MODEL_AND_V112_TEST_OUTCOMES" or
            cfg["systems"] != list(train_cfg["systems"]) or
            cfg["model_count"] != 63 or cfg["count_per_system"] != 1000 or
            launch["passed"] != 63 or launch["models"] != 63 or
            launch["source_hashes"]["config"] != sha(train_path) or
            not cfg["test_labels_after_all_checkpoints_freeze"] or
            cfg["test_used_for_model_selection"] or output.exists()):
        raise ValueError("V112 source models or protocol invalid")
    frozen = []
    for system, activations in train_cfg["systems"].items():
        for activation in activations:
            for variant in train_cfg["variants"]:
                for seed in train_cfg["seeds"]:
                    folder = model_root / system / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    if (metric["status"] != "LRKZ_V111_MATCHED_VALIDATION_SELECTED_CHECKPOINT" or
                            metric["source_hashes"]["config"] != sha(train_path) or
                            metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["test_inputs_or_labels_used_for_selection"]):
                        raise ValueError(f"V112 unfrozen or invalid model: {folder}")
                    frozen.append({"system": system, "activation": activation,
                                   "variant": variant, "seed": seed,
                                   "checkpoint_sha256": sha(checkpoint_path),
                                   "metrics_sha256": sha(metric_path)})
    output.mkdir(parents=True)
    systems = []
    for system in cfg["systems"]:
        physics = make_system(system)
        count = cfg["count_per_system"]
        rng = np.random.default_rng(cfg["test_seed_by_system"][system])
        if system == "ieee118_acpf":
            scale = rng.uniform(.85, 1.15, (count, 1))
            eps = rng.uniform(-.05, .05, (count, physics.parameter_dimension))
            q = scale * (1 + eps)
        elif system == "kuramoto64":
            state = rng.uniform(-.3, .3, (count, physics.state_dimension))
            q = np.asarray([physics.parameter_from_state(row) for row in state])
            z = state
        else:
            q = rng.uniform(-1, 1, (count, physics.parameter_dimension))
        if system != "kuramoto64":
            with ProcessPoolExecutor(max_workers=8) as pool:
                z = np.concatenate(list(pool.map(
                    _generate_chunk, [(system, part) for part in np.array_split(q, 8)])))
        residual = np.asarray([
            np.linalg.norm(physics.residual(state, parameter)) /
            math.sqrt(physics.state_dimension)
            for state, parameter in zip(z, q)])
        if (z.shape != (count, physics.state_dimension) or
                not np.isfinite(z).all() or residual.max() > 1e-8):
            raise ValueError(f"V112 physical labels invalid: {system}")
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            old = {row.tobytes() for row in np.ascontiguousarray(data["q"])}
        earlier = prior_holdouts(root, system)
        for name, folder in (("V66", "LRKZ_H7_EQUAL_SEARCH_HOLDOUT_V66"),
                             ("V71", "LRKZ_CALIBRATED_HOLDOUT_V71"),
                             ("V80", "LRKZ_TEN_SYSTEM_HOLDOUT_V80"),
                             ("V85", "LRKZ_FOUR_ACTIVATION_HOLDOUT_V85"),
                             ("V89", "LRKZ_DRS_STRESS_HOLDOUT_V89"),
                             ("V92", "LRKZ_FAIR_CONTROLS_HOLDOUT_V92"),
                             ("V100", "LRKZ_EXACT_TRACE_HOLDOUT_V100"),
                             ("V107", "LRKZ_FACTORIAL_HOLDOUT_V107")):
            earlier[name] = root / "rebuttal_runs" / folder / system / "labels.npz"
        for path in earlier.values():
            with np.load(path, allow_pickle=False) as data:
                old.update(row.tobytes() for row in np.ascontiguousarray(data["q"]))
        rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(rows)) != count or any(row in old for row in rows):
            raise ValueError(f"V112 input overlap: {system}")
        folder = output / system
        folder.mkdir()
        label_path = folder / "labels.npz"
        np.savez_compressed(label_path, q=q, z=z, physical_residuals=residual)
        systems.append({"system": system, "count": count,
                        "max_physical_label_residual": float(residual.max()),
                        "exact_input_overlap": 0,
                        "dataset_sha256": sha(dataset_path),
                        "labels_sha256": sha(label_path)})
        print(f"V112 {system} labels complete", flush=True)
    report = {"status": "LRKZ_V112_FRESH_PHYSICAL_LABELS_UNEVALUATED",
              "systems": systems, "models_frozen_before_labels": 63,
              "frozen_models": frozen,
              "source_hashes": {"config": sha(config_path),
                                "training_config": sha(train_path),
                                "training_launch": sha(launch_path),
                                "generator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "systems": len(report["systems"])}))


if __name__ == "__main__":
    main()
