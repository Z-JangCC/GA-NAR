"""Build matched physical/random allocation targets from V50 passed Heat gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from rebuttal.run_lrkz_other_systems_gate_v50 import response_bank


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def pi_from_raw(raw: np.ndarray, rank: int, dimension: int) -> np.ndarray:
    dominant = rank * raw[:, :4].mean(axis=(1, 2))
    complement = (dimension - rank) * raw[:, 4:].mean(axis=(1, 2))
    pair = np.stack((dominant, complement), axis=1)
    return pair / pair.sum(axis=1, keepdims=True)


def build(workspace: Path, root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_HEAT_RANK3_PASSED_REVISED_GATE_CONTROLS_V51" or
            config["status"] != "LOCKED_BEFORE_V51_TARGET_AND_MODEL_OUTCOMES" or
            config["system"] != "nonlinear_heat_fem" or
            config["center_count"] != 512 or config["rank"] != 3 or
            config["scale"] != .02 or
            config["random_projector_seeds"] != [2026115100, 2026115101, 2026115102] or
            config["random_direction_seed"] != 2026115032 or
            config["allocation_directions_per_subspace"] != 4 or
            config["allocation_hutchinson_probes_per_center"] != 128 or
            config["workers"] != 32 or config["chunk_size"] != 8 or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["seeds"] != [0, 1, 2] or
            not config["train_centers_only"] or
            config["test_or_validation_targets_used_for_training_or_selection"] or
            not config["new_holdout_required_after_checkpoint_freeze"] or
            not config["revised_source_numeric_gate_pass"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V51 Heat target protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V51 target output exists: {output}")
    gate_path = root / config["source_gate_summary"]
    global_path = root / config["source_global_bank"]
    local_path = root / config["source_allocation_bank"]
    gate_verification_path = root / "audits/lrkz_other_systems_gate_v50_verification.json"
    gate, gate_verified = (json.loads(path.read_text()) for path in
                           (gate_path, gate_verification_path))
    if (gate["status"] != "LRKZ_V50_REVISED_NUMERIC_GATE_PASS" or
            gate["system"] != config["system"] or gate["rank"] != config["rank"] or
            not gate["all_numeric_pass"] or
            gate["source_hashes"]["global_bank"] != sha(global_path) or
            gate["source_hashes"]["allocation_bank"] != sha(local_path) or
            gate_verified["status"] != "PASS_LRKZ_V50_TWO_SYSTEM_REVISED_GATE_BANK_REPLAYS" or
            not gate_verified["systems"][config["system"]]["all_numeric_pass"] or
            gate_verified["systems"][config["system"]]["source_hashes"]["summary"] != sha(gate_path)):
        raise ValueError("V51 source Heat gate not independently verified")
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
        local_indices = local["center_indices"]
        physical_directions = local["directions"]
        hutch = local["hutchinson"]
        physical_raw, physical_valid = local["raw_scores"], local["valid"]
    n, dimension = centers.shape
    physical_projector = np.asarray(gate["projector"])
    if (n != 512 or dimension != q.shape[1] or
            not np.array_equal(indices, local_indices) or
            not np.array_equal(centers, q[indices]) or
            not np.array_equal(states, z[indices]) or
            not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not physical_valid.all() or not np.isfinite(physical_raw).all() or
            abs(np.trace(physical_projector) - config["rank"]) > 1e-10):
        raise ValueError("V51 source centers, states or physical local bank invalid")
    latent = np.random.default_rng(config["random_direction_seed"]).normal(
        size=(n, 8, dimension))
    reconstructed = np.empty_like(latent)
    for sl, operator in ((slice(0, 4), physical_projector),
                         (slice(4, 8), np.eye(dimension) - physical_projector)):
        reconstructed[:, sl] = latent[:, sl] @ operator.T
    reconstructed /= np.linalg.norm(reconstructed, axis=-1, keepdims=True)
    if not np.allclose(reconstructed, physical_directions, rtol=0, atol=1e-12):
        raise ValueError("V51 physical and random latent direction source differs")
    projectors = [physical_projector]
    raw_banks = [physical_raw]
    pi_banks = [pi_from_raw(physical_raw, config["rank"], dimension)]
    wall_times = []
    started = time.perf_counter()
    for seed, random_seed in enumerate(config["random_projector_seeds"]):
        basis, _ = np.linalg.qr(np.random.default_rng(random_seed).normal(
            size=(dimension, dimension)))
        projector = basis[:, :config["rank"]] @ basis[:, :config["rank"]].T
        directions = np.empty_like(latent)
        for sl, operator in ((slice(0, 4), projector),
                             (slice(4, 8), np.eye(dimension) - projector)):
            directions[:, sl] = latent[:, sl] @ operator.T
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        raw, valid, wall = response_bank(
            config["system"], centers, states, q_scale, z_scale,
            directions, hutch, config["scale"],
            config["workers"], config["chunk_size"])
        if not valid.all() or not np.isfinite(raw).all():
            raise ValueError(f"V51 random projector {seed} responses incomplete")
        projectors.append(projector)
        raw_banks.append(raw)
        pi_banks.append(pi_from_raw(raw, config["rank"], dimension))
        wall_times.append(wall)
        print(f"V51 Heat random projector {seed} allocation complete", flush=True)
    total = dimension * physical_raw.mean(axis=(1, 2))
    normalizer = float(total.mean())
    rho = total / (total + normalizer)
    pi = np.stack(pi_banks)
    if (not np.isfinite(rho).all() or
            not np.allclose(pi.sum(axis=-1), 1, rtol=0, atol=1e-10) or
            any(abs(np.trace(projector) - config["rank"]) > 1e-10
                for projector in projectors)):
        raise ValueError("V51 Heat target arrays invalid")
    output.mkdir(parents=True)
    targets_path = output / "targets.npz"
    np.savez_compressed(targets_path, center_indices=indices, centers=centers,
                        rho=rho, pi=pi, projectors=np.stack(projectors),
                        raw_scores=np.stack(raw_banks), hutchinson=hutch)
    result = {
        "status": "LRKZ_V51_HEAT_PASSED_REVISED_GATE_MATCHED_TARGETS",
        "center_count": n, "rank": config["rank"], "scale": config["scale"],
        "projectors": len(projectors),
        "physical_pi_dominant_sd": float(pi[0, :, 0].std(ddof=1)),
        "random_pi_dominant_sd": [float(p[:, 0].std(ddof=1)) for p in pi[1:]],
        "random_response_wall_sec": wall_times,
        "total_wall_sec": time.perf_counter() - started,
        "train_only": True, "test_or_validation_targets_used": False,
        "revised_source_numeric_gate_pass": True,
        "original_appendix_j_certified": False,
        "source_hashes": {
            "config": sha(config_path), "dataset": sha(dataset_path),
            "gate_summary": sha(gate_path), "gate_verification": sha(gate_verification_path),
            "global_bank": sha(global_path), "allocation_bank": sha(local_path),
            "targets": sha(targets_path), "code": sha(Path(__file__)),
        },
        "claim_boundary": "Train-only physical and rank-matched random pi targets with the same response latent directions and Hutchinson probes. Source rank-3 Heat revised numeric gate passed; submitted rank-5 Appendix J bank remains uncertified.",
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
    print(json.dumps({"status": result["status"], "centers": result["center_count"],
                      "rank": result["rank"], "physical_pi_sd":
                          result["physical_pi_dominant_sd"]}, indent=2))


if __name__ == "__main__":
    main()
