"""Build revised exact-trace IEEE rho/pi targets on 1024 train centers."""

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
from rebuttal.run_e04j_exact_trace_v7 import orthogonal_frame


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def score_one(task):
    index, center, state, q_scale, z_scale, retained, basis_r, basis_c, rotation_r, rotation_c = task
    system = make_system("ieee118_acpf")
    probes = np.sqrt(len(center)) * np.eye(len(center))
    directions = np.concatenate((orthogonal_frame(basis_r, rotation_r),
                                 orthogonal_frame(basis_c, rotation_c)))
    values = np.empty(len(center))
    for direction_id, direction in enumerate(directions):
        scores, okay = response_scores_v2(system, state, center, q_scale,
                                          z_scale, retained, direction, .02, probes)
        if not okay:
            raise ValueError(f"V8 physical response failed at center {index}")
        values[direction_id] = float(np.mean(scores))
    return index, values


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_REVISED_EXACT_TRACE_TRAIN_TARGETS_V8" or
            config["center_count"] != 1024 or config["reused_pilot_centers"] != 32 or
            config["rank_mass_rule"] != .80 or config["frame_index"] != 0 or
            config["directions_per_center"] != 99 or
            config["exact_parameter_trace_probes"] != 99 or
            config["scale"] != .02 or config["workers"] != 32 or
            config["test_data_used"]):
        raise ValueError("V8 train-target protocol changed")
    source_path = root / config["source_bank"]
    source_verification = root / config["source_verification"]
    pilot_path = root / config["pilot_bank"]
    pilot_verification = root / config["pilot_verification"]
    dataset_path = root / config["dataset"]
    verified_source = json.loads(source_verification.read_text())
    verified_pilot = json.loads(pilot_verification.read_text())
    if (verified_source["status"] != "PASS_E04J_IEEE_V4_INDEPENDENT_RANK_HYPOTHESIS_NOT_GATE" or
            verified_source["source_hashes"]["response_bank"] != sha(source_path) or
            verified_pilot["status"] != "PASS_E04J_IEEE_V7_EXACT_TRACE_VIABILITY_NOT_GATE" or
            verified_pilot["source_hashes"]["response_bank"] != sha(pilot_path) or
            verified_pilot["reported_S_pi_gate_interpretable"] or
            verified_source["test_data_used"] or verified_pilot["test_data_used"]):
        raise ValueError("V8 exact-trace sources are not verified")
    with np.load(source_path, allow_pickle=False) as source:
        indices, centers, states = (source[key] for key in
                                    ("center_indices", "centers", "states"))
        original_scores, original_directions = source["scores"], source["directions"]
    with np.load(pilot_path, allow_pickle=False) as pilot:
        if (not np.array_equal(indices[:32], pilot["center_indices"]) or
                not np.array_equal(centers[:32], pilot["centers"]) or
                not np.array_equal(states[:32], pilot["states"])):
            raise ValueError("V8 pilot prefix does not match source centers")
        basis_r, basis_c = pilot["basis_dominant"], pilot["basis_complement"]
        prefix_scores = pilot["directional_frobenius_scores"][:, 0]
        pilot_rotation_r = pilot["rotations_dominant"]
        pilot_rotation_c = pilot["rotations_complement"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if (not np.isin(indices, dataset["train"]).all() or
                np.intersect1d(indices, dataset["val"]).size or
                np.intersect1d(indices, dataset["test"]).size or
                not np.array_equal(centers, dataset["q"][indices])):
            raise ValueError("V8 exact-trace targets are not train-only")
    moment = np.einsum("nk,nki,nkj->ij", original_scores,
                       original_directions, original_directions) / 1024
    projector, rank, _ = extract_dominant_response_subspace(
        project_response_operator(moment)[0], mass=.80)
    if (rank != 5 or
            not np.allclose(basis_r @ basis_r.T, projector, rtol=0, atol=1e-10) or
            not np.allclose(basis_c @ basis_c.T, np.eye(99) - projector,
                            rtol=0, atol=1e-10)):
        raise ValueError("V8 projector differs from independent rank pilot")
    rotations_r = scientific_rng("dominant_subspace_latent", config["dominant_rotation_namespace"]).normal(
        size=(1024, 2, rank, rank))
    rotations_c = scientific_rng("complement_latent", config["complement_rotation_namespace"]).normal(
        size=(1024, 2, 99 - rank, 99 - rank))
    if (not np.array_equal(rotations_r[:32], pilot_rotation_r) or
            not np.array_equal(rotations_c[:32], pilot_rotation_c)):
        raise ValueError("V8 rotation sequence differs from the frozen V7 prefix")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V8 exact-trace targets exist; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    response = np.full((1024, 99), np.nan)
    response[:32] = prefix_scores
    tasks = [(i, centers[i], states[i], q_scale, z_scale, retained,
              basis_r, basis_c, rotations_r[i, 0], rotations_c[i, 0])
             for i in range(32, 1024)]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(score_one, task) for task in tasks]
        for future in as_completed(futures):
            index, values = future.result()
            response[index] = values
            if (index + 1) % 64 == 0:
                print(f"V8 exact-trace center {index + 1}/1024", flush=True)
    wall = time.perf_counter() - started
    if not np.isfinite(response).all() or np.any(response < 0):
        raise ValueError("V8 physical response bank is invalid")
    tau_r = response[:, :rank].sum(axis=1)
    tau_c = response[:, rank:].sum(axis=1)
    tau = tau_r + tau_c
    rho_normalizer = float(tau.mean())
    rho = tau / (tau + rho_normalizer)
    pi_dominant = tau_r / tau
    pi = np.stack((pi_dominant, 1 - pi_dominant), axis=1)
    bank_out = output / "response_bank.npz"
    target_out = output / "geometry_targets.npz"
    np.savez_compressed(bank_out, center_indices=indices, centers=centers,
                        directional_frobenius_scores=response,
                        basis_dominant=basis_r, basis_complement=basis_c,
                        projector=projector)
    np.savez_compressed(target_out, center_indices=indices, centers=centers,
                        rho=rho, pi=pi, projector=projector,
                        rho_normalizer=np.asarray(rho_normalizer))
    report = {"status": "E04J_IEEE_V8_EXACT_TRACE_TRAIN_TARGETS_EXPLORATORY",
              "centers": 1024, "reused_prefix_centers": 32,
              "rank": rank, "rank_mass_rule": .80,
              "rho_mean": float(rho.mean()),
              "rho_sample_sd": float(np.std(rho, ddof=1)),
              "pi_dominant_mean": float(pi_dominant.mean()),
              "pi_dominant_sample_sd": float(np.std(pi_dominant, ddof=1)),
              "pi_dominant_min": float(pi_dominant.min()),
              "pi_dominant_max": float(pi_dominant.max()),
              "new_response_calls": 992 * 99,
              "new_wall_sec": wall,
              "test_data_used": False,
              "paper_faithful_targets_certified": False,
              "full_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path),
                                "source_bank": sha(source_path),
                                "source_verification": sha(source_verification),
                                "pilot_bank": sha(pilot_path),
                                "pilot_verification": sha(pilot_verification),
                                "dataset": sha(dataset_path),
                                "response_bank": sha(bank_out),
                                "geometry_targets": sha(target_out),
                                "code": sha(Path(__file__))},
              "scope": "Full Frobenius-trace rho/pi targets on 1024 train-only centers under the revised 80%-mass projector; V7's first 32 physical responses are reused exactly. These are exploratory targets and cannot be called Appendix J-certified or submitted Full GANR supervision."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.config, args.out)
    print(json.dumps({"status": report["status"], "pi_dominant_sample_sd":
                      report["pi_dominant_sample_sd"], "new_wall_sec":
                      report["new_wall_sec"]}, indent=2))


if __name__ == "__main__":
    main()
