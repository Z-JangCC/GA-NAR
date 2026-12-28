"""Replay V89 model residuals and shared physical DRS stress endpoints."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from rebuttal.evaluate_lrkz_common_grid_v80 import source_data
from rebuttal.generate_lrkz_common_grid_v80 import load_system
from rebuttal.run_lrkz_branch_balance_pilot_v68 import sha


def verify(workspace: Path, root: Path, summary_path: Path,
           output: Path) -> dict:
    report = json.loads(summary_path.read_text())
    config_path = root / "configs/lrkz_drs_stress_v88.json"
    config = json.loads(config_path.read_text())
    v85 = json.loads((root / config["source_v85_protocol"]).read_text())
    common = json.loads((root / v85["source_v80_protocol"]).read_text())
    label_root = root / "rebuttal_runs/LRKZ_DRS_STRESS_HOLDOUT_V89"
    label_summary_path = label_root / "summary.json"
    if (report["status"] != "LRKZ_V89_NEW_HOLDOUT_DRS_STRESS_COMPLETE" or
            report["systems"] != 10 or report["settings"] != 40 or
            report["models"] != 360 or
            report["model_selection_used_holdout"] or
            not report["same_physical_drs_probes_all_arms"] or
            report["source_hashes"]["config"] != sha(config_path) or
            report["source_hashes"]["label_summary"] != sha(label_summary_path)):
        raise ValueError("V89 complete matched stress matrix invalid")
    checked = 0
    for system in config["systems"]:
        label_path = label_root / system / "labels.npz"
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        norm, projectors, _, _, _ = source_data(workspace, root, common, system)
        physics = load_system(root, common, system)
        target = (z[:, norm["retained_output_indices"].astype(int)]
                  if system == "ieee118_acpf" else z)
        y = ((target - norm["z_mean"]) / norm["z_scale"]).astype(np.float32)
        probe_path = root / "rebuttal_runs/LRKZ_DRS_STRESS_PROBES_V88" / system / "targets.npz"
        manifest_path = probe_path.with_name("manifest.json")
        manifest = json.loads(manifest_path.read_text())
        if (manifest["status"] != "LRKZ_V88_SHARED_PHYSICAL_DRS_STRESS_PROBES_FROZEN" or
                manifest["source_hashes"]["probe_targets"] != sha(probe_path)):
            raise ValueError(f"V89 probe source mismatch: {system}")
        with np.load(probe_path, allow_pickle=False) as data:
            indices, directions = data["indices"], data["directions"]
            endpoint_q, endpoint_z = data["endpoint_q"], data["endpoint_z"]
            projector = data["physical_projector"]
            h = float(data["scale"])
        if (len(indices) != 64 or
                endpoint_q.shape != (64, 2, 2, physics.parameter_dimension) or
                endpoint_z.shape != (64, 2, 2, physics.state_dimension) or
                not np.allclose(projector, projectors[0], atol=1e-10, rtol=0)):
            raise ValueError(f"V89 probe dimensions/projector mismatch: {system}")
        for j, index in enumerate(indices):
            for branch, operator in enumerate((projector,
                                               np.eye(physics.parameter_dimension) - projector)):
                direction = directions[j, branch]
                if (not np.allclose(operator @ direction, direction, atol=1e-8, rtol=0) or
                        abs(np.linalg.norm(direction) - 1) > 1e-10):
                    raise ValueError(f"V89 probe direction invalid: {system}")
                for sign, multiplier in ((0, 1), (1, -1)):
                    qp, zp = endpoint_q[j, branch, sign], endpoint_z[j, branch, sign]
                    expected = q[index] + multiplier * h * norm["q_scale"] * direction
                    if (not np.allclose(qp, expected, atol=1e-12, rtol=0) or
                            np.linalg.norm(physics.residual(zp, qp), ord=np.inf) > 1e-8):
                        raise ValueError(f"V89 physical probe endpoint invalid: {system}")
        for row in (item for item in report["rows"] if item["system"] == system):
            vector_path = (summary_path.parent / system / row["activation"] /
                           row["variant"] / str(row["seed"]) / "predictions.npz")
            if (row["vector_sha256"] != sha(vector_path) or
                    row["probe_sha256"] != sha(probe_path) or
                    row["labels_sha256"] != sha(label_path)):
                raise ValueError(f"V89 model vector source mismatch: {vector_path}")
            with np.load(vector_path, allow_pickle=False) as data:
                center_pred = data["center_pred_std"]
                center_physical = data["center_physical"]
                center_residual = data["center_residual"]
                stress_pred = data["stress_pred_std"]
                stress_residual = data["stress_residual"]
            if (center_pred.shape != y.shape or
                    center_physical.shape != (len(q), physics.state_dimension) or
                    stress_pred.shape != (64, 2, 2, y.shape[1]) or
                    stress_residual.shape != (64, 2, 2)):
                raise ValueError(f"V89 model vector shape mismatch: {vector_path}")
            reduced = center_pred * norm["z_scale"] + norm["z_mean"]
            if system == "ieee118_acpf":
                keep = norm["retained_output_indices"].astype(int)
                removed = norm["removed_output_indices"].astype(int)
                if (not np.allclose(center_physical[:, keep], reduced, atol=1e-9, rtol=1e-9) or
                        not np.allclose(center_physical[:, removed], norm["fixed_output_values"],
                                        atol=1e-9, rtol=1e-9)):
                    raise ValueError(f"V89 IEEE center reconstruction invalid: {vector_path}")
            elif not np.allclose(center_physical, reduced, atol=1e-9, rtol=1e-9):
                raise ValueError(f"V89 center reconstruction invalid: {vector_path}")
            replay_center = np.asarray([
                np.linalg.norm(physics.residual(state, parameter)) /
                math.sqrt(physics.state_dimension)
                for state, parameter in zip(center_physical, q)])
            if not np.allclose(replay_center, center_residual, atol=1e-10, rtol=1e-10):
                raise ValueError(f"V89 center residual replay failed: {vector_path}")
            replay_stress = np.empty_like(stress_residual)
            for branch in range(2):
                for sign in range(2):
                    state = stress_pred[:, branch, sign] * norm["z_scale"] + norm["z_mean"]
                    if system == "ieee118_acpf":
                        full = np.empty((64, physics.state_dimension))
                        full[:, norm["retained_output_indices"].astype(int)] = state
                        full[:, norm["removed_output_indices"].astype(int)] = norm["fixed_output_values"]
                        state = full
                    replay_stress[:, branch, sign] = [
                        np.linalg.norm(physics.residual(zi, qi)) /
                        math.sqrt(physics.state_dimension)
                        for zi, qi in zip(state, endpoint_q[:, branch, sign])]
            if not np.allclose(replay_stress, stress_residual, atol=1e-10, rtol=1e-10):
                raise ValueError(f"V89 stress residual replay failed: {vector_path}")
            drs = stress_residual[:, 0].ravel()
            complement = stress_residual[:, 1].ravel()
            tail = math.ceil(.1 * len(center_residual))
            checks = ((row["mse_std"], np.mean((center_pred - y)**2)),
                      (row["center_residual_mean"], center_residual.mean()),
                      (row["center_residual_p95"], np.quantile(center_residual, .95)),
                      (row["center_residual_worst_decile"],
                       np.sort(center_residual)[-tail:].mean()),
                      (row["drs_stress_residual_mean"], drs.mean()),
                      (row["drs_stress_residual_p95"], np.quantile(drs, .95)),
                      (row["complement_stress_residual_mean"], complement.mean()),
                      (row["complement_stress_residual_p95"], np.quantile(complement, .95)))
            if any(abs(float(saved) - float(replayed)) > 1e-12 for saved, replayed in checks):
                raise ValueError(f"V89 summary metric mismatch: {vector_path}")
            checked += 1
    if checked != 360:
        raise ValueError("V89 missing model rows")
    verification = {"status": "PASS_LRKZ_V89_360_DRS_STRESS_EQUATION_REPLAYS",
                    "systems": 10, "settings": 40, "models": checked,
                    "source_hashes": {"evaluation": sha(summary_path),
                                      "config": sha(config_path),
                                      "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(verification, indent=2) + "\n")
    return verification


def main():
    parser = argparse.ArgumentParser()
    for name in ("workspace", "root", "summary", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.workspace.resolve(), args.root.resolve(),
                    args.summary.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "models": result["models"]}, indent=2))


if __name__ == "__main__":
    main()
