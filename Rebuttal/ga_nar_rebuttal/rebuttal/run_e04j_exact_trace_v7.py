"""Evaluate revised IEEE allocation with exact JVP trace and orthogonal frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import (extract_dominant_response_subspace,
                                          project_response_operator)
from ganar.protocol.rng import scientific_rng
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e04j_direction_budget_pilot import signal_ratio


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def orthogonal_frame(basis: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    frame, _ = np.linalg.qr(rotation)
    return (basis @ frame).T


def center_chunk(task):
    (index, center, state, q_scale, z_scale, retained, basis_r, basis_c,
     rotations_r, rotations_c) = task
    system = make_system("ieee118_acpf")
    exact_probes = np.sqrt(len(center)) * np.eye(len(center))
    scores = np.empty((2, len(center)), dtype=np.float64)
    for frame_id in range(2):
        directions = np.concatenate((orthogonal_frame(basis_r, rotations_r[frame_id]),
                                     orthogonal_frame(basis_c, rotations_c[frame_id])))
        for direction_id, direction in enumerate(directions):
            values, valid = response_scores_v2(system, state, center, q_scale,
                                               z_scale, retained, direction,
                                               0.02, exact_probes)
            if not valid:
                raise ValueError(f"V7 exact-trace physical response invalid: center {index}")
            scores[frame_id, direction_id] = float(np.mean(values))
    return index, scores


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_REVISED_RANK_EXACT_TRACE_ORTHOGONAL_V7" or
            config["center_count"] != 32 or config["rank_mass_rule"] != .80 or
            config["independent_orthogonal_frames"] != 2 or
            config["directions_per_frame"] != 99 or
            config["exact_parameter_trace_probes"] != 99 or
            config["scale"] != .02 or config["workers"] != 32 or
            config["test_data_used"]):
        raise ValueError("V7 exact-trace protocol changed")
    bank_path = root / config["source_bank"]
    verification_path = root / config["source_verification"]
    dataset_path = root / config["dataset"]
    verified = json.loads(verification_path.read_text())
    if (verified["status"] != "PASS_E04J_IEEE_V4_INDEPENDENT_RANK_HYPOTHESIS_NOT_GATE" or
            verified["source_hashes"]["response_bank"] != sha(bank_path) or
            verified["test_data_used"] or verified["full_appendix_j_certified"]):
        raise ValueError("V4 revised rank source is not verified")
    with np.load(bank_path, allow_pickle=False) as bank:
        indices, centers, states = (bank[key][:32] for key in
                                    ("center_indices", "centers", "states"))
        scores, directions = bank["scores"], bank["directions"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if (not np.isin(indices, dataset["train"]).all() or
                np.intersect1d(indices, dataset["val"]).size or
                np.intersect1d(indices, dataset["test"]).size or
                not np.array_equal(centers, dataset["q"][indices])):
            raise ValueError("V7 centers are not from the frozen train bank")
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / len(scores)
    projected, _, _ = project_response_operator(moment)
    projector, rank, _ = extract_dominant_response_subspace(projected, mass=.80)
    if rank != verified["rows"][1]["rank"]:
        raise ValueError("V7 revised rank differs from independent V4 audit")
    eigenvalues, eigenvectors = np.linalg.eigh(projector)
    basis_r = eigenvectors[:, eigenvalues > .5]
    basis_c = eigenvectors[:, eigenvalues <= .5]
    if basis_r.shape != (99, rank) or basis_c.shape != (99, 99 - rank):
        raise ValueError("V7 projector basis is incomplete")
    rotations_r = scientific_rng("dominant_subspace_latent", config["dominant_rotation_namespace"]).normal(
        size=(32, 2, rank, rank))
    rotations_c = scientific_rng("complement_latent", config["complement_rotation_namespace"]).normal(
        size=(32, 2, 99 - rank, 99 - rank))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V7 exact-trace output exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    tasks = [(i, centers[i], states[i], q_scale, z_scale, retained,
              basis_r, basis_c, rotations_r[i], rotations_c[i]) for i in range(32)]
    response = np.full((32, 2, 99), np.nan)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(center_chunk, task) for task in tasks]
        for future in as_completed(futures):
            index, values = future.result()
            response[index] = values
            print(f"V7 exact-trace center {index} complete", flush=True)
    wall = time.perf_counter() - started
    if not np.isfinite(response).all():
        raise ValueError("V7 exact-trace response bank is incomplete")
    taus_r = response[:, :, :rank].sum(axis=-1)
    taus_c = response[:, :, rank:].sum(axis=-1)
    pi = taus_r / (taus_r + taus_c)
    tau = taus_r + taus_c
    rho_normalizer = float(tau.mean())
    rho = tau / (tau + rho_normalizer)
    q_alloc = float(np.mean(np.sqrt(pi[:, 0] * pi[:, 1]) +
                            np.sqrt((1 - pi[:, 0]) * (1 - pi[:, 1]))))
    s_pi = signal_ratio(pi[:, 0], pi[:, 1])
    s_rho = signal_ratio(rho[:, 0], rho[:, 1])
    bank_out = output / "response_bank.npz"
    np.savez_compressed(bank_out, center_indices=indices, centers=centers,
                        states=states, projector=projector,
                        basis_dominant=basis_r, basis_complement=basis_c,
                        rotations_dominant=rotations_r,
                        rotations_complement=rotations_c,
                        directional_frobenius_scores=response,
                        pi_dominant=pi, rho=rho)
    report = {"status": "E04J_IEEE_V7_EXACT_TRACE_ORTHOGONAL_PILOT_NOT_CERTIFIED",
              "centers": 32, "rank": rank,
              "independent_frames_per_center": 2,
              "directions_per_frame": 99,
              "exact_parameter_trace_probes": 99,
              "response_calls": 32 * 2 * 99,
              "wall_sec": wall,
              "Q_alloc": q_alloc, "S_pi": s_pi, "S_rho": s_rho,
              "pi_dominant_mean": float(pi.mean()),
              "pi_dominant_between_center_sd": float(np.std(pi.mean(axis=1), ddof=1)),
              "pi_dominant_min": float(pi.min()),
              "pi_dominant_max": float(pi.max()),
              "test_data_used": False, "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "source_bank": sha(bank_path),
                                "source_verification": sha(verification_path),
                                "dataset": sha(dataset_path),
                                "response_bank": sha(bank_out),
                                "code": sha(Path(__file__))},
              "scope": "Two independently rotated full orthonormal frames in rank-5 and complement spaces, with exact 99-probe parameter Frobenius trace on 32 train-only centers. This high-cost revised estimator is a viability pilot, not the submitted eight-direction/eight-Hutchinson Appendix J protocol."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.config, args.out)
    print(json.dumps({"status": report["status"], "Q_alloc": report["Q_alloc"],
                      "S_pi": report["S_pi"], "S_rho": report["S_rho"]}, indent=2))


if __name__ == "__main__":
    main()
