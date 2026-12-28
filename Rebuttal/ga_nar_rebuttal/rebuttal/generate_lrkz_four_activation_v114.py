"""Freeze 108 exact-U models, then generate a new common physical test set."""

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
    old_path = root / cfg["source_original_training_protocol"]
    new_path = root / cfg["source_completion_training_protocol"]
    old, new = (json.loads(path.read_text()) for path in (old_path, new_path))
    source = json.loads((root / old["source_training_data_protocol"]).read_text())
    old_root, new_root = (root / cfg[key] for key in
                          ("original_model_root", "completion_model_root"))
    new_launch_path = new_root / "launch_summary.json"
    launch = json.loads(new_launch_path.read_text())
    full = {(system, activation) for system in cfg["systems"]
            for activation in cfg["activations"]}
    old_settings = {(system, activation) for system, acts in old["systems"].items()
                    for activation in acts}
    new_settings = {(system, activation) for system, acts in new["systems"].items()
                    for activation in acts}
    shared_fields = ("source_training_data_protocol", "target_root",
                     "target_verification", "variants", "seeds",
                     "rank_by_system", "geometry_center_train_fraction",
                     "geometry_split_seed", "stage_a", "stage_b",
                     "descriptor_path_frozen_during_stage_b",
                     "same_graph_total_and_stage_b_trainable_parameters_within_setting",
                     "uniform_realized_allocation_tolerance",
                     "train_centers_only_for_geometry",
                     "test_or_holdout_used_for_training_or_selection")
    if (cfg["protocol_id"] != "LRKZ_V114_THREE_SYSTEM_FOUR_ACTIVATION_EXACT_U_HOLDOUT" or
            cfg["status"] != "LOCKED_BEFORE_V113_COMPLETION_AND_V114_TEST_OUTCOMES" or
            old_settings | new_settings != full or old_settings & new_settings or
            any(old[field] != new[field] for field in shared_fields) or
            old["variants"] != new["variants"] or old["seeds"] != new["seeds"] or
            cfg["variants"] != old["variants"] or cfg["seeds"] != old["seeds"] or
            launch["passed"] != 45 or launch["models"] != 45 or
            launch["source_hashes"]["config"] != sha(new_path) or
            cfg["model_count"] != 108 or cfg["count_per_system"] != 1000 or
            not cfg["all_models_frozen_before_test_labels"] or
            cfg["test_used_for_model_selection"] or output.exists()):
        raise ValueError("V114 common model or holdout protocol invalid")
    frozen = []
    training_code = root / "rebuttal/train_lrkz_exact_trace_v99.py"
    for system, activation in sorted(full):
        source_root = old_root if (system, activation) in old_settings else new_root
        source_cfg = old_path if (system, activation) in old_settings else new_path
        for variant in cfg["variants"]:
            for seed in cfg["seeds"]:
                folder = source_root / system / activation / variant / str(seed)
                metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                metric = json.loads(metric_path.read_text())
                if (metric["status"] != "LRKZ_V99_EXACT_TRACE_MATCHED_CHECKPOINT" or
                        metric["source_hashes"]["config"] != sha(source_cfg) or
                        metric["source_hashes"]["training_code"] != sha(training_code) or
                        metric["source_hashes"]["exact_targets"] !=
                        sha(root / old["target_root"] / system / "targets.npz") or
                        metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric["descriptor_stage_epochs_completed"] != 300 or
                        metric["prediction_stage_epochs_completed"] != 400 or
                        metric["test_or_holdout_used_for_training_or_selection"]):
                    raise ValueError(f"V114 model freeze or budget invalid: {folder}")
                frozen.append({"system": system, "activation": activation,
                               "variant": variant, "seed": seed,
                               "source": "V99" if source_root == old_root else "V113",
                               "checkpoint_sha256": sha(checkpoint_path),
                               "metrics_sha256": sha(metric_path),
                               "stage_b_trainable_parameters": metric["stage_b_trainable_parameters"]})
    if len(frozen) != 108:
        raise ValueError("V114 incomplete frozen model matrix")
    for system, activation in sorted(full):
        matched = [row for row in frozen if row["system"] == system and
                   row["activation"] == activation]
        if (len(matched) != 9 or
                len({row["stage_b_trainable_parameters"] for row in matched}) != 1):
            raise ValueError(f"V114 unequal P/R/U capacity: {system}/{activation}")
    output.mkdir(parents=True)
    reports = []
    for system in cfg["systems"]:
        physics = make_system(system)
        count = cfg["count_per_system"]
        rng = np.random.default_rng(cfg["test_seed_by_system"][system])
        if system == "ieee118_acpf":
            scale = rng.uniform(.85, 1.15, (count, 1))
            eps = rng.uniform(-.05, .05, (count, physics.parameter_dimension))
            q = scale * (1 + eps)
        elif system == "kuramoto64":
            z = rng.uniform(-.3, .3, (count, physics.state_dimension))
            q = np.asarray([physics.parameter_from_state(state) for state in z])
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
                not np.isfinite(z).all() or not np.isfinite(residual).all() or
                residual.max() > 1e-8):
            raise ValueError(f"V114 physical label invalid: {system}")
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            seen = {row.tobytes() for row in np.ascontiguousarray(data["q"])}
        prior = prior_holdouts(root, system)
        for name, folder in (("V66", "LRKZ_H7_EQUAL_SEARCH_HOLDOUT_V66"),
                             ("V71", "LRKZ_CALIBRATED_HOLDOUT_V71"),
                             ("V80", "LRKZ_TEN_SYSTEM_HOLDOUT_V80"),
                             ("V85", "LRKZ_FOUR_ACTIVATION_HOLDOUT_V85"),
                             ("V89", "LRKZ_DRS_STRESS_HOLDOUT_V89"),
                             ("V92", "LRKZ_FAIR_CONTROLS_HOLDOUT_V92"),
                             ("V100", "LRKZ_EXACT_TRACE_HOLDOUT_V100"),
                             ("V107", "LRKZ_FACTORIAL_HOLDOUT_V107"),
                             ("V112", "LRKZ_RESIDUAL_SELECTION_HOLDOUT_V112")):
            prior[name] = root / "rebuttal_runs" / folder / system / "labels.npz"
        for path in prior.values():
            with np.load(path, allow_pickle=False) as data:
                seen.update(row.tobytes() for row in np.ascontiguousarray(data["q"]))
        rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(rows)) != count or any(row in seen for row in rows):
            raise ValueError(f"V114 input overlap: {system}")
        folder = output / system
        folder.mkdir()
        label_path = folder / "labels.npz"
        np.savez_compressed(label_path, q=q, z=z, physical_residuals=residual)
        reports.append({"system": system, "count": count,
                        "max_physical_label_residual": float(residual.max()),
                        "exact_input_overlap": 0,
                        "dataset_sha256": sha(dataset_path),
                        "labels_sha256": sha(label_path)})
        print(f"V114 {system} physical labels complete", flush=True)
    result = {"status": "LRKZ_V114_FRESH_FOUR_ACTIVATION_LABELS_UNEVALUATED",
              "systems": reports, "models_frozen_before_labels": 108,
              "frozen_models": frozen,
              "source_hashes": {"config": sha(config_path),
                                "original_training": sha(old_path),
                                "completion_training": sha(new_path),
                                "completion_launch": sha(new_launch_path),
                                "generator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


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
