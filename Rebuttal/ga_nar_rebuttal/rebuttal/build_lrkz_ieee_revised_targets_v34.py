"""Bind rank-4 train-only IEEE targets and recompute random-arm allocations."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator
from ganar.protocol.rng import scientific_rng
from rebuttal.run_abok_v19_ieee_independent_gate import response_bank


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def allocation(raw: np.ndarray, rank: int, dimension: int) -> np.ndarray:
    dominant = rank * raw[:, :4].mean(axis=(1, 2))
    complement = (dimension - rank) * raw[:, 4:].mean(axis=(1, 2))
    pair = np.stack((dominant, complement), axis=1)
    return pair / pair.sum(axis=1, keepdims=True)


def build(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_REVISED_GATE_Q4_V34" or
            config["status"] != "LOCKED_BEFORE_V34_TARGET_CONSTRUCTION" or
            config["center_count"] != 1024 or config["expected_rank"] != 4 or
            config["rank_mass_rule"] != .8 or config["scale"] != .02 or
            config["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            config["seeds"] != [0, 1, 2] or config["test_used_for_selection"] or
            not config["target_centers_train_only"] or
            not config["new_holdout_required_after_checkpoint_freeze"] or
            config["original_appendix_j_certified"] or config["paper_faithful_submitted_claim"]):
        raise ValueError("V34 target protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V34 targets already exist: {output}")
    source_paths = {key: root / config[key] for key in
                    ("source_gate_summary", "source_gate_verification", "source_global_bank",
                     "source_allocation_bank", "dataset", "gate_config")}
    gate = json.loads(source_paths["source_gate_summary"].read_text())
    verified = json.loads(source_paths["source_gate_verification"].read_text())
    gate_config = json.loads(source_paths["gate_config"].read_text())
    if (gate["status"] != "V21_REVISED_GATE_PASS" or not gate["all_numeric_pass"] or
            gate["rank"] != 4 or gate["original_appendix_j_certified"] or
            verified["status"] != "PASS_V21_INDEPENDENT_PHYSICAL_GATE_REPLAY" or
            not verified["numeric_gate_pass"] or verified["rank"] != 4 or
            verified["original_appendix_j_certified"] or
            gate["source_hashes"]["global_bank"] != sha(source_paths["source_global_bank"]) or
            gate["source_hashes"]["allocation_bank"] != sha(source_paths["source_allocation_bank"])):
        raise ValueError("V34 source revised gate is not independently verified")
    with np.load(source_paths["dataset"], allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q, q_scale, z_scale = data["q"], data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
    with np.load(source_paths["source_global_bank"], allow_pickle=False) as bank:
        indices, centers, states = (bank[key] for key in ("center_indices", "centers", "states"))
        directions, raw_scores = bank["directions"], bank["raw_scores"]
    with np.load(source_paths["source_allocation_bank"], allow_pickle=False) as bank:
        allocation_indices, physical_raw, hutch = (bank[key] for key in
                                                   ("center_indices", "raw_scores", "hutchinson"))
    if (len(indices) != config["center_count"] or
            not np.array_equal(indices, allocation_indices) or
            not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices])):
        raise ValueError("V34 centers are not the frozen train-only gate centers")
    n, dimension = centers.shape
    scores = raw_scores.mean(axis=-1)
    with threadpool_limits(limits=1):
        moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / n
        projected, _, _ = project_response_operator(moment)
        physical_projector, rank, _ = extract_dominant_response_subspace(
            projected, mass=config["rank_mass_rule"])
    if rank != config["expected_rank"] or not np.allclose(
            physical_projector @ physical_projector, physical_projector, rtol=0, atol=1e-10):
        raise ValueError("V34 physical projector failed rank/idempotence")
    total = dimension * physical_raw.mean(axis=(1, 2))
    normalizer = float(total.mean())
    rho = total / (total + normalizer)
    physical_pi = allocation(physical_raw, rank, dimension)
    latent = scientific_rng("allocation_latent", gate_config["allocation_direction_namespace"]).normal(
        size=(n, 8, dimension))
    projectors = [physical_projector]
    pi_targets = [physical_pi]
    random_raw = []
    random_walls = []
    started = time.perf_counter()
    for seed in config["random_projector_seeds"]:
        basis, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(dimension, dimension)))
        projector = basis[:, :rank] @ basis[:, :rank].T
        local = np.empty_like(latent)
        for sl, operator in ((slice(0, 4), projector),
                             (slice(4, 8), np.eye(dimension) - projector)):
            local[:, sl] = latent[:, sl] @ operator.T
        local /= np.linalg.norm(local, axis=-1, keepdims=True)
        raw, valid, wall = response_bank(
            centers, states, q_scale, z_scale, retained, local, hutch,
            config["scale"], gate_config["workers"], gate_config["chunk_size"])
        if not valid.all() or not np.isfinite(raw).all():
            raise ValueError(f"V34 random-projector physical responses invalid: {seed}")
        projectors.append(projector)
        pi_targets.append(allocation(raw, rank, dimension))
        random_raw.append(raw)
        random_walls.append(wall)
        print(f"V34 random projector {seed} physical allocation complete", flush=True)
    pi = np.stack(pi_targets)
    if (pi.shape != (4, n, 2) or not np.isfinite(pi).all() or
            not np.allclose(pi.sum(axis=-1), 1, rtol=0, atol=1e-10) or
            not np.isfinite(rho).all() or
            any(abs(np.trace(projector) - rank) > 1e-10 for projector in projectors)):
        raise ValueError("V34 target arrays invalid")
    output.mkdir(parents=True, exist_ok=True)
    target_path = output / "targets.npz"
    np.savez_compressed(target_path, center_indices=indices, centers=centers,
                        rho=rho, pi=pi, projectors=np.stack(projectors),
                        random_raw_scores=np.stack(random_raw))
    report = {
        "status": "LRKZ_V34_REVISED_GATE_IEEE_TRAIN_ONLY_TARGETS",
        "protocol_id": config["protocol_id"], "center_count": n,
        "dimension": dimension, "rank": rank,
        "physical_rho_sd": float(rho.std(ddof=1)),
        "physical_pi_dominant_sd": float(pi[0, :, 0].std(ddof=1)),
        "random_pi_dominant_sd": [float(item[:, 0].std(ddof=1)) for item in pi[1:]],
        "random_response_wall_sec": random_walls,
        "total_wall_sec": time.perf_counter() - started,
        "revised_source_gate_pass": True,
        "original_appendix_j_certified": False,
        "train_centers_only": True, "test_data_used": False,
        "source_hashes": {**{key: sha(path) for key, path in source_paths.items()},
                          "config": sha(config_path), "code": sha(Path(__file__)),
                          "targets": sha(target_path)},
        "claim_boundary": "Rank-4 physical projector comes from an independently verified revised IEEE train-only gate. Random projectors are rank-matched and their pi targets are recomputed from physical responses. This does not retroactively certify submitted Appendix J or imply model benefit."
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "center_count", "rank", "physical_rho_sd", "physical_pi_dominant_sd")}, indent=2))


if __name__ == "__main__":
    main()
