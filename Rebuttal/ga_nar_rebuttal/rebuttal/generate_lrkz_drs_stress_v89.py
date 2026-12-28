"""Create a new ten-system holdout for DRS-aligned equation stress."""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ganar.data.dataset import _generate_chunk
from rebuttal.generate_lrkz_common_grid_v80 import (
    development_inputs, load_system, source_family,
)
from rebuttal.lrkz_four_activation_sources_v85 import frozen_models
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def generate(workspace: Path, root: Path, config_path: Path,
             output: Path) -> dict:
    config = json.loads(config_path.read_text())
    v85_path = root / config["source_v85_protocol"]
    v85 = json.loads(v85_path.read_text())
    common = json.loads((root / v85["source_v80_protocol"]).read_text())
    v85_audit_path = root / config["source_v85_evaluation_audit"]
    v85_audit = json.loads(v85_audit_path.read_text())
    if (config["protocol_id"] != "LRKZ_DRS_ALIGNED_PHYSICAL_STRESS_V88" or
            config["status"] != "LOCKED_BEFORE_V89_TEST_LABELS_AND_STRESS_OUTCOMES" or
            config["systems"] != v85["systems"] or
            config["activations"] != ["relu", "gelu", "softplus", "swiglu"] or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["seeds"] != [0, 1, 2] or
            config["model_count"] != 360 or
            config["holdout_count_per_system"] != 512 or
            not config["physical_drs_projector_shared_by_all_arms"] or
            not config["same_solver_validity_rule_directions_and_input_indices_all_arms"] or
            config["test_or_holdout_used_for_model_selection"] or
            v85_audit["status"] != "PASS_LRKZ_V85_360_MODEL_VECTOR_AND_EQUATION_REPLAY"):
        raise ValueError("V89 prelocked physical-stress protocol invalid")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    frozen = frozen_models(root, v85)
    reports = []
    for system in config["systems"]:
        physics = load_system(root, common, system)
        rng = np.random.default_rng(config["holdout_seed_by_system"][system])
        count = config["holdout_count_per_system"]
        family = source_family(common, system)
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
            q = physics.sample_parameters(count, seed=config["holdout_seed_by_system"][system])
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
                not np.isfinite(z).all() or residual.max() > 1e-8):
            raise ValueError(f"V89 physical labels invalid: {system}")
        old, prior = development_inputs(workspace, root, common, system)
        prior.extend([root / "rebuttal_runs/LRKZ_TEN_SYSTEM_HOLDOUT_V80" /
                      system / "labels.npz",
                      root / "rebuttal_runs/LRKZ_FOUR_ACTIVATION_HOLDOUT_V85" /
                      system / "labels.npz"])
        rows_before = {row.tobytes() for row in np.ascontiguousarray(old)}
        previous_hashes = {}
        for path in prior:
            with np.load(path, allow_pickle=False) as data:
                rows_before.update(row.tobytes() for row in np.ascontiguousarray(data["q"]))
            previous_hashes[str(path)] = sha(path)
        row_bytes = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(row_bytes)) != count or any(row in rows_before for row in row_bytes):
            raise ValueError(f"V89 overlaps development or previous tests: {system}")
        folder = output / system
        folder.mkdir(parents=True)
        label_path = folder / "labels.npz"
        np.savez_compressed(label_path, q=q, z=z,
                            physical_residuals=residual)
        reports.append({"system": system, "family": family,
                        "count": count, "seed": config["holdout_seed_by_system"][system],
                        "max_physical_residual": float(residual.max()),
                        "exact_input_overlap": 0,
                        "labels_sha256": sha(label_path),
                        "previous_holdout_hashes": previous_hashes})
        print(f"V89 {system} physical labels complete", flush=True)
    report = {"status": "LRKZ_V89_TEN_SYSTEM_FRESH_STRESS_LABELS_UNEVALUATED",
              "systems": reports, "frozen_models": frozen,
              "models_frozen_before_labels": 360,
              "model_selection_used_holdout": False,
              "source_hashes": {"config": sha(config_path),
                                "v85_evaluation_audit": sha(v85_audit_path),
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
                      "models": len(report["frozen_models"])}, indent=2))


if __name__ == "__main__":
    main()
