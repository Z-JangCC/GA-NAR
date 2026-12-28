"""Independently verify IEEE v2 chunks and sampled physical responses."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.systems import make_system
from rebuttal.finalize_ieee_geometry_v2 import worker_fingerprint
from rebuttal.response_v2 import response_scores_v2


SCALE_VALUES = (0.02, 0.01, 0.005, 0.0025)
SCORE_PROBES = ((0, 0, 0), (512, 2, 3), (1023, 3, 7))
ALLOCATION_PROBES = ((0, 0), (512, 4), (1023, 7))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path, dataset: Path) -> dict:
    root, dataset = root.resolve(), dataset.resolve()
    score_report = json.loads((root / "score_report.json").read_text())
    geometry_meta = json.loads((root / "geometry.json").read_text())
    gate = json.loads((root / "gate_summary.json").read_text())
    allocation_config = json.loads((root / "allocation_config.json").read_text())
    if (score_report["code_sha256"] != sha(Path(__file__).with_name("build_ieee_geometry_v2.py")) or
            score_report["response_code_sha256"] != sha(Path(__file__).with_name("response_v2.py")) or
            any(allocation_config.get(key) != value for key, value in worker_fingerprint().items())):
        raise ValueError("IEEE v2 score or allocation worker dependencies changed")
    score_bank_path = root / "score_bank.npz"
    geometry_path = root / "geometry.npz"
    if (score_report["dataset_sha256"] != sha(dataset) or
            score_report["score_bank_sha256"] != sha(score_bank_path) or
            gate["geometry_npz_sha256"] != sha(geometry_path) or
            gate["geometry_json_sha256"] != sha(root / "geometry.json") or
            gate["gate_csv_sha256"] != sha(root / "gate_recomputed.csv")):
        raise ValueError("IEEE v2 dataset, bank, geometry or gate hash changed")
    if gate["status"] != "FAIL_NECESSARY_CRITERIA" or gate["full_appendix_j_certified"]:
        raise ValueError("unexpected IEEE v2 gate status")
    with np.load(dataset, allow_pickle=False) as data:
        q = data["q"]
        train = data["train"].astype(int)
        q_scale = data["q_scale"]
        z_scale = data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        removed = data["removed_output_indices"].astype(int)
        fixed = data["fixed_output_values"]
        reduced_states = data["z"]
    if not np.array_equal(removed, [121]) or len(retained) != 180:
        raise ValueError("IEEE v2 output reduction changed")
    with np.load(score_bank_path, allow_pickle=False) as bank:
        scores, raw_scores, valid = bank["scores"], bank["raw_scores"], bank["valid"]
        centers, states, indices = bank["centers"], bank["states"], bank["center_indices"]
        directions, hutchinson = bank["directions"], bank["hutchinson"]
        latent_r, latent_c = bank["dominant_latent"], bank["complement_latent"]
    with np.load(geometry_path, allow_pickle=False) as geometry:
        raw_allocation = geometry["raw_allocation"]
        if not all(np.array_equal(geometry[key], value) for key, value in (
                ("scores", scores), ("raw_scores", raw_scores), ("valid", valid),
                ("centers", centers), ("states", states),
                ("center_indices", indices), ("directions", directions),
                ("hutchinson", hutchinson))):
            raise ValueError("score bank and finalized geometry arrays differ")
    if (scores.shape != (1024, 4, 8) or raw_scores.shape != (1024, 4, 8, 8)
            or raw_allocation.shape != (1024, 8, 8)
            or not valid.all() or not np.isfinite(raw_allocation).all()
            or len(np.unique(indices)) != 1024 or not np.isin(indices, train).all()
            or not np.array_equal(centers, q[indices])):
        raise ValueError("IEEE v2 geometry shape, coverage or train centers changed")
    expected_states = np.empty_like(states)
    expected_states[:, retained] = reduced_states[indices]
    expected_states[:, removed] = fixed
    if not np.array_equal(states, expected_states):
        raise ValueError("IEEE v2 full physical states differ from reduced train states")
    score_chunks = score_report["score_chunks_sha256"]
    allocation_chunks = geometry_meta["allocation_chunk_sha256"]
    for kind, expected, folder in (
            ("score", score_chunks, root / "score_chunks"),
            ("allocation", allocation_chunks, root / "allocation_chunks")):
        covered = np.zeros(1024, dtype=bool)
        for filename, expected_hash in expected.items():
            path = folder / filename
            if sha(path) != expected_hash:
                raise ValueError(f"{kind} chunk hash changed: {path}")
            with np.load(path, allow_pickle=False) as chunk:
                start, stop = int(chunk["start"]), int(chunk["stop"])
                if not 0 <= start < stop <= 1024 or covered[start:stop].any():
                    raise ValueError(f"{kind} chunk overlaps or exceeds bank: {path}")
                if kind == "score":
                    matches = (np.array_equal(chunk["scores"], scores[start:stop]) and
                               np.array_equal(chunk["valid"], valid[start:stop]) and
                               np.array_equal(chunk["raw_scores"], raw_scores[start:stop]))
                else:
                    matches = np.array_equal(chunk["raw_allocation"], raw_allocation[start:stop])
                    dominant = geometry_meta["rank"] * raw_allocation[start:stop, :4].mean(axis=(1, 2))
                    complement = (directions.shape[-1] - geometry_meta["rank"]) * raw_allocation[start:stop, 4:].mean(axis=(1, 2))
                    matches = matches and np.allclose(chunk["allocation"], np.stack((dominant, complement), axis=1), rtol=1e-12, atol=1e-15)
                if not matches:
                    raise ValueError(f"{kind} chunk disagrees with assembled bank: {path}")
                covered[start:stop] = True
        if not covered.all():
            raise ValueError(f"{kind} chunks do not cover all centers")
    system = make_system("ieee118_acpf")
    projector = np.asarray(geometry_meta["projector"], dtype=np.float64)
    complement_projector = np.eye(projector.shape[0]) - projector
    max_score_difference = 0.0
    for center, scale_index, direction_index in SCORE_PROBES:
        values, ok = response_scores_v2(
            system, states[center], centers[center], q_scale, z_scale, retained,
            directions[center, direction_index], SCALE_VALUES[scale_index],
            hutchinson[center])
        if not ok:
            raise ValueError("sampled score response failed physical continuation")
        max_score_difference = max(max_score_difference, float(np.max(np.abs(
            values - raw_scores[center, scale_index, direction_index]))))
    max_allocation_difference = 0.0
    for center, direction_index in ALLOCATION_PROBES:
        if direction_index < 4:
            direction = projector @ latent_r[center, direction_index]
        else:
            direction = complement_projector @ latent_c[center, direction_index - 4]
        direction /= np.linalg.norm(direction)
        values, ok = response_scores_v2(
            system, states[center], centers[center], q_scale, z_scale, retained,
            direction, float(geometry_meta["h_pi"]), hutchinson[center])
        if not ok:
            raise ValueError("sampled allocation response failed physical continuation")
        max_allocation_difference = max(max_allocation_difference, float(np.max(np.abs(
            values - raw_allocation[center, direction_index]))))
    if max(max_score_difference, max_allocation_difference) > 1e-10:
        raise ValueError("sampled physical response differs from saved bank")
    score_difference_report = 0.0 if max_score_difference < 1e-12 else max_score_difference
    allocation_difference_report = 0.0 if max_allocation_difference < 1e-12 else max_allocation_difference
    return {"status": "PASS_INDEPENDENT_CHUNKS_AND_PHYSICS_SPOT_CHECKS",
            "score_chunks": len(score_chunks), "allocation_chunks": len(allocation_chunks),
            "centers": 1024, "score_spot_checks": len(SCORE_PROBES),
            "allocation_spot_checks": len(ALLOCATION_PROBES),
            "max_score_abs_difference": score_difference_report,
            "max_allocation_abs_difference": allocation_difference_report,
            "dataset_sha256": sha(dataset), "score_bank_sha256": sha(score_bank_path),
            "geometry_npz_sha256": sha(geometry_path),
            "gate_summary_sha256": sha(root / "gate_summary.json"),
            "allocation_config_sha256": sha(root / "allocation_config.json"),
            "gate_status": gate["status"],
            "full_appendix_j_certified": False,
            "scope": "All chunks and assembled arrays, plus six fixed physical spot checks; not a full independent replay of every JVP."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.geometry, args.dataset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
