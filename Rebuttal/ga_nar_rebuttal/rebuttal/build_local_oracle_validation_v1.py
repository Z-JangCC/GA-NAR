"""Exact V97-compatible rho/pi on fixed supervised-validation points."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.build_lrkz_orthonormal_response_targets_v96 import allocation
from rebuttal.run_abok_v19_ieee_independent_gate import response_bank as ieee_response_bank
from rebuttal.run_lrkz_equal_search_v65 import source_paths
from rebuttal.run_lrkz_other_systems_gate_v50 import response_bank as other_response_bank


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(workspace: Path, root: Path, output: Path, system: str) -> dict:
    config_path = root / "configs/local_oracle_validation_v1.json"
    config = json.loads(config_path.read_text())
    if (config["protocol"] != "LOCAL_ORACLE_VALIDATION_V1" or
            config["status"] != "LOCKED_BEFORE_VALIDATION_ORACLE_INTERVENTIONS" or
            system not in config["systems"] or not config["no_test_inputs_or_targets"] or
            config["projector_index"] != 0 or config["basis_indices"] != [0, 1] or
            config["response_scale"] != .02):
        raise ValueError("oracle validation protocol mismatch")
    v99 = json.loads((root / "configs/lrkz_exact_trace_training_v99.json").read_text())
    source = json.loads((root / v99["source_training_data_protocol"]).read_text())
    dataset_path, _, _ = source_paths(workspace, root, source, system)
    bank_path = root / v99["target_root"] / system / "targets.npz"
    bank_summary_path = bank_path.with_name("summary.json")
    bank_summary = json.loads(bank_summary_path.read_text())
    if (not bank_summary["target_reliability_gate_pass"] or
            bank_summary["source_hashes"]["targets"] != sha(bank_path)):
        raise ValueError("exact train bank failed reliability/source audit")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        val_ids = dataset["val"].astype(int)
        chosen = np.sort(np.random.default_rng(
            config["selection_seed_by_system"][system]).choice(
                val_ids, config["validation_points_per_system"], replace=False))
        if len(np.unique(chosen)) != len(chosen) or np.intersect1d(chosen, dataset["test"]).size:
            raise ValueError("validation oracle selection overlaps test")
        q = dataset["q"][chosen]
        z_reduced = dataset["z"][chosen]
        q_mean, q_scale = dataset["q_mean"], dataset["q_scale"]
        z_mean, z_scale = dataset["z_mean"], dataset["z_scale"]
        if system == "ieee118_acpf":
            retained = dataset["retained_output_indices"].astype(int)
            removed = dataset["removed_output_indices"].astype(int)
            z = np.empty((len(q), int(dataset["original_output_dimension"])))
            z[:, retained] = z_reduced
            z[:, removed] = dataset["fixed_output_values"]
        else:
            retained = None
            z = z_reduced
    with np.load(bank_path, allow_pickle=False) as bank:
        bases = bank["orthonormal_bases"][0].copy()
        rank = int(round(np.trace(bank["projectors"][0])))
        train_total_mean = float(bank["response_scores"].sum(axis=-1).mean())
    physics = make_system(system)
    residuals = np.asarray([np.linalg.norm(physics.residual(zz, qq)) /
                            math.sqrt(physics.state_dimension) for zz, qq in zip(z, q)])
    if residuals.max() > 1e-7:
        raise ValueError(f"validation states are not physical solves: {system} {residuals.max()}")
    d = q.shape[1]
    exact_hutch = np.broadcast_to(np.sqrt(d) * np.eye(d), (len(q), d, d))
    scores = np.empty((2, len(q), d), dtype=np.float64)
    for basis_index in (0, 1):
        directions = np.broadcast_to(bases[basis_index].T, (len(q), d, d))
        if system == "ieee118_acpf":
            raw, valid, _ = ieee_response_bank(
                q, z, q_scale, z_scale, retained, directions, exact_hutch,
                .02, config["workers"], config["chunk_size"])
        else:
            raw, valid, _ = other_response_bank(
                system, q, z, q_scale, z_scale, directions, exact_hutch,
                .02, config["workers"], config["chunk_size"])
        if not valid.all() or not np.isfinite(raw).all():
            raise ValueError(f"incomplete validation exact response: {system}/{basis_index}")
        scores[basis_index] = raw.mean(axis=-1)
    totals = scores.sum(axis=-1)
    total = totals.mean(axis=0)
    rho = total / (total + train_total_mean)
    pi0 = np.mean([allocation(scores[i], rank)[0] for i in (0, 1)], axis=0)
    pi = np.stack((pi0, 1-pi0), axis=1)
    rho_basis = totals / (totals + train_total_mean)
    pi_basis = np.stack([allocation(scores[i], rank)[0] for i in (0, 1)])
    folder = output / system
    folder.mkdir(parents=True, exist_ok=False)
    target_path = folder / "targets.npz"
    np.savez_compressed(target_path, indices=chosen, q=q, z=z_reduced,
                        x=(q-q_mean)/q_scale, y=(z_reduced-z_mean)/z_scale,
                        rho=rho, pi=pi, scores=scores,
                        physical_residuals=residuals)
    result = {"protocol": config["protocol"], "system": system, "activation":
              config["activation_by_system"][system], "count": len(q), "rank": rank,
              "rho_mean": float(rho.mean()), "rho_sd": float(rho.std()),
              "pi_dominant_mean": float(pi0.mean()), "pi_dominant_sd": float(pi0.std()),
              "rho_basis_split_rmse": float(np.mean((rho_basis[0]-rho_basis[1])**2)**.5),
              "pi_basis_split_rmse": float(np.mean((pi_basis[0]-pi_basis[1])**2)**.5),
              "source_state_residual_max": float(residuals.max()),
              "sources": {"config": sha(config_path), "dataset": sha(dataset_path),
                          "exact_bank": sha(bank_path), "exact_bank_summary": sha(bank_summary_path),
                          "targets": sha(target_path), "builder": sha(Path(__file__))}}
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--system", required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.workspace.resolve(), args.root.resolve(),
                           args.out.resolve(), args.system), indent=2))


if __name__ == "__main__":
    main()
