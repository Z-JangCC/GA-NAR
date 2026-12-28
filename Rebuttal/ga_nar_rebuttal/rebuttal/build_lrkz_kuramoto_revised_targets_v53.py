"""Build Kuramoto rank-1 physical and matched random allocation targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_heat_revised_targets_v51 import pi_from_raw, sha
from rebuttal.run_lrkz_other_systems_gate_v50 import response_bank


def build(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_KURAMOTO_RANK1_PASSED_REVISED_GATE_CONTROLS_V53" or
            config["status"] != "LOCKED_BEFORE_V53_TARGET_AND_MODEL_OUTCOMES" or
            config["system"] != "kuramoto64" or config["center_count"] != 512 or
            config["rank"] != 1 or config["scale"] != .02 or
            config["random_projector_seeds"] != [2026115300, 2026115301, 2026115302] or
            config["random_direction_seed"] != 2026115031 or
            config["allocation_directions_per_subspace"] != 4 or
            config["allocation_hutchinson_probes_per_center"] != 128 or
            config["workers"] != 32 or config["chunk_size"] != 8 or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["seeds"] != [0, 1, 2] or not config["train_centers_only"] or
            config["test_or_validation_targets_used_for_training_or_selection"] or
            not config["new_holdout_required_after_checkpoint_freeze"] or
            not config["revised_source_numeric_gate_pass"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V53 Kuramoto target protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V53 target output exists: {output}")
    gate_path = root / config["source_gate_summary"]
    global_path = root / config["source_global_bank"]
    local_path = root / config["source_allocation_bank"]
    gate_verify_path = root / "audits/lrkz_other_systems_gate_v50_verification.json"
    gate, gate_verified = (json.loads(path.read_text()) for path in
                           (gate_path, gate_verify_path))
    if (gate["status"] != "LRKZ_V50_REVISED_NUMERIC_GATE_PASS" or
            gate["system"] != "kuramoto64" or gate["rank"] != 1 or
            not gate["all_numeric_pass"] or
            gate["source_hashes"]["global_bank"] != sha(global_path) or
            gate["source_hashes"]["allocation_bank"] != sha(local_path) or
            gate_verified["status"] != "PASS_LRKZ_V50_TWO_SYSTEM_REVISED_GATE_BANK_REPLAYS" or
            gate_verified["systems"]["kuramoto64"]["source_hashes"]["summary"] != sha(gate_path)):
        raise ValueError("V53 source gate invalid")
    dataset_path = (workspace / config["source_release"] / "data_store/processed" /
                    config["system"] / "dataset.npz")
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
    with np.load(global_path, allow_pickle=False) as global_bank:
        indices, centers, states = (global_bank[key] for key in
                                    ("center_indices", "centers", "states"))
    with np.load(local_path, allow_pickle=False) as local:
        local_indices, physical_directions, hutch, physical_raw, physical_valid = (
            local[key] for key in
            ("center_indices", "directions", "hutchinson", "raw_scores", "valid"))
    n, dimension = centers.shape
    physical_projector = np.asarray(gate["projector"])
    if (n != 512 or dimension != 63 or
            not np.array_equal(indices, local_indices) or
            not np.array_equal(centers, q[indices]) or
            not np.array_equal(states, z[indices]) or
            not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not physical_valid.all() or not np.isfinite(physical_raw).all() or
            abs(np.trace(physical_projector) - 1) > 1e-10):
        raise ValueError("V53 train-only source centers or responses invalid")
    latent = np.random.default_rng(config["random_direction_seed"]).normal(
        size=(n, 8, dimension))
    reconstructed = np.empty_like(latent)
    for sl, projector in ((slice(0, 4), physical_projector),
                          (slice(4, 8), np.eye(dimension) - physical_projector)):
        reconstructed[:, sl] = latent[:, sl] @ projector.T
    reconstructed /= np.linalg.norm(reconstructed, axis=-1, keepdims=True)
    if not np.allclose(reconstructed, physical_directions, rtol=0, atol=1e-12):
        raise ValueError("V53 common direction bank does not replay")
    projectors = [physical_projector]
    raw_banks = [physical_raw]
    pi_banks = [pi_from_raw(physical_raw, 1, dimension)]
    wall_times = []
    for seed, random_seed in enumerate(config["random_projector_seeds"]):
        basis, _ = np.linalg.qr(np.random.default_rng(random_seed).normal(
            size=(dimension, dimension)))
        projector = basis[:, :1] @ basis[:, :1].T
        directions = np.empty_like(latent)
        for sl, operator in ((slice(0, 4), projector),
                             (slice(4, 8), np.eye(dimension) - projector)):
            directions[:, sl] = latent[:, sl] @ operator.T
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        raw, valid, wall = response_bank(
            "kuramoto64", centers, states, q_scale, z_scale, directions, hutch,
            .02, config["workers"], config["chunk_size"])
        if not valid.all() or not np.isfinite(raw).all():
            raise ValueError(f"V53 random projector {seed} response incomplete")
        projectors.append(projector)
        raw_banks.append(raw)
        pi_banks.append(pi_from_raw(raw, 1, dimension))
        wall_times.append(wall)
        print(f"V53 Kuramoto random projector {seed} complete", flush=True)
    total = dimension * physical_raw.mean(axis=(1, 2))
    normalizer = float(total.mean())
    rho = total / (total + normalizer)
    pi = np.stack(pi_banks)
    if not np.isfinite(rho).all() or not np.allclose(pi.sum(-1), 1, rtol=0, atol=1e-10):
        raise ValueError("V53 allocation target invalid")
    output.mkdir(parents=True)
    target_path = output / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        rho=rho, pi=pi, projectors=np.stack(projectors),
                        raw_scores=np.stack(raw_banks), hutchinson=hutch)
    result = {
        "status": "LRKZ_V53_KURAMOTO_PASSED_REVISED_GATE_MATCHED_TARGETS",
        "center_count": n, "rank": 1, "scale": .02, "projectors": 4,
        "physical_pi_dominant_sd": float(pi[0, :, 0].std(ddof=1)),
        "random_pi_dominant_sd": [float(p[:, 0].std(ddof=1)) for p in pi[1:]],
        "random_response_wall_sec": wall_times,
        "train_only": True, "test_or_validation_targets_used": False,
        "revised_source_numeric_gate_pass": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                          "gate_summary": sha(gate_path), "gate_verification": sha(gate_verify_path),
                          "global_bank": sha(global_path), "allocation_bank": sha(local_path),
                          "targets": sha(target_path), "code": sha(Path(__file__))},
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.workspace.resolve(), args.root.resolve(),
                   args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "pi_sd":
                      result["physical_pi_dominant_sd"]}, indent=2))


if __name__ == "__main__":
    main()
