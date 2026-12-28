"""Generate one fresh 512-input holdout per system after 180 models freeze."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system
from rebuttal.build_lrkz_cross_system_data_v74 import load_system as load_v74, sha
from rebuttal.run_lrkz_equal_search_v65 import source_paths
from rebuttal.systems.cross_domain_v76 import load_system as load_v76


def source_family(config: dict, system: str) -> str:
    families = {"original": config["original_systems"],
                "v74": config["v74_systems"],
                "v76": config["v76_systems"]}
    matched = [family for family, systems in families.items() if system in systems]
    if len(matched) != 1:
        raise ValueError(f"V80 system family ambiguous: {system}")
    return matched[0]


def model_sources(root: Path, config: dict):
    v70 = json.loads((root / config["source_v70_protocol"]).read_text())
    for system in config["systems"]:
        for activation in config["activations"]:
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    family = source_family(config, system)
                    if family == "original":
                        cohort = "v70" if activation in v70["systems"][system] else "v79"
                        folder = root / ("rebuttal_runs/LRKZ_CALIBRATED_FULL_TRAIN_V70" if
                                         cohort == "v70" else
                                         "rebuttal_runs/LRKZ_COMMON_ACTIVATION_TRAIN_V79")
                    elif family == "v74":
                        cohort = "v74"
                        folder = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_TRAIN_V74"
                    else:
                        cohort = "v76"
                        folder = root / "rebuttal_runs/LRKZ_NEW_DOMAINS_TRAIN_V76"
                    yield system, activation, variant, seed, cohort, folder / system / activation / variant / str(seed)


def check_frozen_models(root: Path, config: dict) -> list[dict]:
    expected = {
        "v70": ("source_v70_training_verification", "PASS_LRKZ_V70_63_MATCHED_FROZEN_CHECKPOINTS", 63),
        "v79": ("source_v79_training_verification", "PASS_LRKZ_V79_27_MATCHED_COMMON_ACTIVATION_CHECKPOINTS", 27),
        "v74": ("source_v74_training_verification", "PASS_LRKZ_V74_72_MATCHED_CROSS_SYSTEM_CHECKPOINTS", 72),
        "v76": ("source_v76_training_verification", "PASS_LRKZ_V76_54_MATCHED_NEW_DOMAIN_CHECKPOINTS", 54),
    }
    for key, (source_key, status, count) in expected.items():
        audit = json.loads((root / config[source_key]).read_text())
        if audit["status"] != status or audit["models"] != count:
            raise ValueError(f"V80 source model audit incomplete: {key}")
    frozen = []
    for system, activation, variant, seed, cohort, folder in model_sources(root, config):
        metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
        metric = json.loads(metric_path.read_text())
        if (metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                metric["test_or_holdout_used_for_training_or_selection"]):
            raise ValueError(f"V80 model not frozen: {folder}")
        frozen.append({"system": system, "activation": activation,
                       "variant": variant, "seed": seed, "cohort": cohort,
                       "checkpoint_sha256": sha(checkpoint_path),
                       "metrics_sha256": sha(metric_path)})
    if len(frozen) != config["model_count"] or len({
            (row["system"], row["activation"], row["variant"], row["seed"])
            for row in frozen}) != config["model_count"]:
        raise ValueError("V80 180-model common grid incomplete")
    return frozen


def load_system(root: Path, config: dict, system: str):
    family = source_family(config, system)
    if family == "original":
        return make_system(system)
    if family == "v74":
        source = json.loads((root / config["source_v74_protocol"]).read_text())
        return load_v74(root, source, system)
    return load_v76(system)


def development_inputs(workspace: Path, root: Path, config: dict,
                       system: str) -> tuple[np.ndarray, list[Path]]:
    family = source_family(config, system)
    prior = []
    if family == "original":
        source = json.loads((root / config["source_original_protocol"]).read_text())
        dataset_path, _, _ = source_paths(workspace, root, source, system)
        with np.load(dataset_path, allow_pickle=False) as data:
            old = data["q"]
        prior = [root / "rebuttal_runs/LRKZ_H7_EQUAL_SEARCH_HOLDOUT_V66" /
                 system / "labels.npz",
                 root / "rebuttal_runs/LRKZ_CALIBRATED_HOLDOUT_V71" /
                 system / "labels.npz"]
    elif family == "v74":
        dataset_path = root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_DATA_V74" / system / "train_val.npz"
        with np.load(dataset_path, allow_pickle=False) as data:
            old = np.concatenate((data["q_train"], data["q_val"]))
        prior = [root / "rebuttal_runs/LRKZ_CROSS_SYSTEM_HOLDOUT_V75" /
                 system / "labels.npz"]
        source = json.loads((root / config["source_v74_protocol"]).read_text())
        source_dataset = source["systems"][system]["source_dataset"]
        if source_dataset:
            with np.load(root / source_dataset, allow_pickle=False) as data:
                old = np.concatenate((old, data["q_test"]))
    else:
        dataset_path = root / "rebuttal_runs/LRKZ_NEW_DOMAINS_DATA_V76" / system / "train_val.npz"
        with np.load(dataset_path, allow_pickle=False) as data:
            old = np.concatenate((data["q_train"], data["q_val"]))
        prior = [root / "rebuttal_runs/LRKZ_NEW_DOMAINS_HOLDOUT_V77" /
                 system / "labels.npz"]
    return old, prior


def generate(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_TEN_SYSTEM_COMMON_GELU_SOFTPLUS_V80" or
            config["status"] != "LOCKED_BEFORE_V79_MODEL_COMPLETION_AND_V80_TEST_LABELS" or
            len(config["systems"]) != 10 or
            config["activations"] != ["gelu", "softplus"] or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["seeds"] != [0, 1, 2] or
            config["test_count_per_system"] != 512 or
            config["model_count"] != 180 or
            not config["holdout_generated_after_all_models_freeze"] or
            config["test_or_holdout_used_for_training_or_selection"]):
        raise ValueError("V80 locked common-grid protocol invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    frozen = check_frozen_models(root, config)
    reports = []
    for system in config["systems"]:
        physics = load_system(root, config, system)
        rng = np.random.default_rng(config["test_seed_by_system"][system])
        count = config["test_count_per_system"]
        family = source_family(config, system)
        if system == "ieee118_acpf":
            scale = rng.uniform(.85, 1.15, (count, 1))
            eps = rng.uniform(-.05, .05, (count, physics.parameter_dimension))
            q = scale * (1 + eps)
        elif system == "kuramoto64":
            z = rng.uniform(-.3, .3, (count, physics.state_dimension))
            q = np.asarray([physics.parameter_from_state(state) for state in z])
        elif system == "nonlinear_heat_fem":
            q = rng.uniform(-1, 1, (count, physics.parameter_dimension))
        else:
            q = physics.sample_parameters(count, seed=config["test_seed_by_system"][system])
        if system == "kuramoto64":
            pass
        elif family == "original":
            with ProcessPoolExecutor(max_workers=8) as pool:
                z = np.concatenate(list(pool.map(
                    _generate_chunk, [(system, chunk)
                                      for chunk in np.array_split(q, 8)])))
        else:
            z = physics.solve_states(q)
        residual = np.asarray([
            np.linalg.norm(physics.residual(state, parameter)) /
            math.sqrt(physics.state_dimension)
            for state, parameter in zip(z, q)])
        if (q.shape != (count, physics.parameter_dimension) or
                z.shape != (count, physics.state_dimension) or
                not np.isfinite(z).all() or not np.isfinite(residual).all() or
                residual.max() > 1e-8):
            raise ValueError(f"V80 physical labels invalid: {system}")
        old, prior = development_inputs(workspace, root, config, system)
        old_rows = {row.tobytes() for row in np.ascontiguousarray(old)}
        prior_hashes = {}
        for path in prior:
            with np.load(path, allow_pickle=False) as data:
                old_rows.update(row.tobytes() for row in np.ascontiguousarray(data["q"]))
            prior_hashes[str(path)] = sha(path)
        rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(rows)) != count or any(row in old_rows for row in rows):
            raise ValueError(f"V80 test input overlaps development or earlier holdout: {system}")
        folder = output / system
        folder.mkdir(parents=True)
        label_path = folder / "labels.npz"
        np.savez_compressed(label_path, q=q, z=z, physical_residuals=residual)
        reports.append({"system": system, "family": family,
                        "count": count, "seed": config["test_seed_by_system"][system],
                        "max_physical_residual": float(residual.max()),
                        "exact_input_overlap": 0,
                        "labels_sha256": sha(label_path),
                        "prior_holdout_sha256": prior_hashes})
        print(f"V80 {system} labels complete", flush=True)
    report = {"status": "LRKZ_V80_TEN_SYSTEM_FRESH_LABELS_UNEVALUATED",
              "systems": reports, "models_frozen_before_test_generation": 180,
              "frozen_models": frozen,
              "test_or_holdout_used_for_training_or_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "v79_training_verification": sha(
                                    root / config["source_v79_training_verification"]),
                                "generator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    report = generate(args.workspace.resolve(), args.root.resolve(),
                      args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"],
                      "systems": len(report["systems"]),
                      "frozen_models": len(report["frozen_models"])}, indent=2))


if __name__ == "__main__":
    main()
