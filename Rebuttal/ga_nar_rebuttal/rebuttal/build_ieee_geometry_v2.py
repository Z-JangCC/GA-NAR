"""Resumable train-only IEEE response bank for the 180-output protocol."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np

from ganar.data.geometry import build_geometry_banks
from ganar.protocol.reproducibility import protocol_hash
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2


SCALES = (0.02, 0.01, 0.005, 0.0025)
SYSTEM = "ieee118_acpf"
PROTOCOL = "REBUTTAL_IEEE_OUTPUT_V2_GEOMETRY_CANDIDATE"
# The v2 dataset/response artifacts were generated under this protocol-file
# digest. Pinning it prevents an older installed release from changing the
# train-only center order during verification.
CENTER_SELECTION_PROTOCOL_HASH = "42a9bf510d45be017a25f4670a68e30e75b87f635506bf148e5548d35d7b0cda"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def center_indices(train: np.ndarray, count: int) -> np.ndarray:
    keys = [hashlib.sha256(
        f"{CENTER_SELECTION_PROTOCOL_HASH}|{SYSTEM}|{int(index)}|geometry_order".encode()).hexdigest()
        for index in train]
    return train[np.argsort(keys)[:count]]


def score_chunk(task: tuple) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
    start, q, z, q_scale, z_scale, retained, directions, hutchinson = task
    system = make_system(SYSTEM)
    raw = np.full((len(q), len(SCALES), directions.shape[1], hutchinson.shape[1]), np.nan)
    valid = np.zeros((len(q), len(SCALES), directions.shape[1]), dtype=bool)
    for center, (qq, zz) in enumerate(zip(q, z)):
        for scale_index, h in enumerate(SCALES):
            for direction_index, direction in enumerate(directions[center]):
                values, ok = response_scores_v2(
                    system, zz, qq, q_scale, z_scale, retained, direction, h,
                    hutchinson[center])
                if ok:
                    raw[center, scale_index, direction_index] = values
                    valid[center, scale_index, direction_index] = True
    return start, np.mean(raw, axis=-1), valid, raw


def build(args: argparse.Namespace) -> dict:
    dataset = args.dataset.resolve()
    output = args.out.resolve()
    if not 1 <= args.centers <= 4096 or args.workers < 1 or args.chunk_size < 1:
        raise ValueError("centers, workers and chunk size must be positive; centers <= 4096")
    with np.load(dataset, allow_pickle=False) as data:
        q, z_reduced = data["q"], data["z"]
        train = data["train"].astype(int)
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        removed = data["removed_output_indices"].astype(int)
        fixed = data["fixed_output_values"]
        full_dimension = int(data["original_output_dimension"])
    if (full_dimension != 181 or len(retained) != 180 or not np.array_equal(removed, [121])
            or len(np.intersect1d(train, center_indices(train, args.centers))) != args.centers):
        raise ValueError("IEEE v2 data and train-only centers failed preflight")
    indices = center_indices(train, args.centers)
    centers = q[indices]
    states = np.empty((args.centers, full_dimension), dtype=np.float64)
    states[:, retained] = z_reduced[indices]
    states[:, removed] = fixed
    banks = build_geometry_banks(args.centers, q.shape[1], namespace=SYSTEM)
    config = {"protocol": PROTOCOL, "dataset_sha256": sha(dataset),
              "code_sha256": sha(Path(__file__)),
              "response_code_sha256": sha(Path(__file__).with_name("response_v2.py")),
              "centers": args.centers, "center_indices_sha256": array_sha(indices),
              "q_sha256": array_sha(centers), "z_sha256": array_sha(states),
              "direction_sha256": array_sha(banks.directions),
              "hutchinson_sha256": array_sha(banks.hutchinson),
              "candidate_scales": SCALES, "output_dimension": len(retained),
              "geometry_gate_certified": False,
              "scientific_performance_result": False}
    output.mkdir(parents=True, exist_ok=True)
    config_path = output / "score_config.json"
    if config_path.exists() and json.loads(config_path.read_text()) != json.loads(json.dumps(config)):
        raise ValueError("existing score bank has a different data, code or center configuration")
    if not config_path.exists():
        config_path.write_text(json.dumps(config, indent=2) + "\n")
    chunk_root = output / "score_chunks"
    chunk_root.mkdir(exist_ok=True)
    tasks = []
    chunks = []
    for start in range(0, args.centers, args.chunk_size):
        stop = min(start + args.chunk_size, args.centers)
        target = chunk_root / f"{start:04d}_{stop:04d}.npz"
        chunks.append((start, stop, target))
        if not target.exists():
            tasks.append((start, centers[start:stop], states[start:stop], q_scale,
                          z_scale, retained, banks.directions[start:stop],
                          banks.hutchinson[start:stop]))
    if tasks:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(score_chunk, task): task[0] for task in tasks}
            for finished in as_completed(futures):
                start, scores, valid, raw = finished.result()
                stop = start + len(scores)
                target = chunk_root / f"{start:04d}_{stop:04d}.npz"
                temporary = target.with_suffix(".tmp.npz")
                np.savez_compressed(temporary, start=start, stop=stop, scores=scores,
                                    valid=valid, raw_scores=raw)
                temporary.replace(target)
                print(f"IEEE v2 response centers {start}:{stop} complete", flush=True)
    scores = np.empty((args.centers, len(SCALES), 8), dtype=np.float64)
    valid = np.empty(scores.shape, dtype=bool)
    raw = np.empty((*scores.shape, 8), dtype=np.float64)
    chunk_hashes = {}
    for start, stop, target in chunks:
        with np.load(target, allow_pickle=False) as part:
            if int(part["start"]) != start or int(part["stop"]) != stop or (
                    part["scores"].shape != (stop - start, len(SCALES), 8)
                    or part["valid"].shape != (stop - start, len(SCALES), 8)
                    or part["raw_scores"].shape != (stop - start, len(SCALES), 8, 8)):
                raise ValueError(f"invalid saved score chunk: {target}")
            scores[start:stop] = part["scores"]
            valid[start:stop] = part["valid"]
            raw[start:stop] = part["raw_scores"]
        chunk_hashes[target.name] = sha(target)
    bank = output / "score_bank.npz"
    np.savez_compressed(bank, scores=scores, valid=valid, raw_scores=raw,
                        directions=banks.directions, hutchinson=banks.hutchinson,
                        dominant_latent=banks.dominant_latent,
                        complement_latent=banks.complement_latent,
                        centers=centers, states=states, center_indices=indices)
    report = {**config, "status": "RESPONSES_COMPLETE_GATE_NOT_CERTIFIED",
              "score_bank_sha256": sha(bank), "score_chunks_sha256": chunk_hashes,
              "valid_fraction_by_scale": valid.mean(axis=(0, 2)).tolist(),
              "all_scores_finite": bool(np.isfinite(scores).all())}
    (output / "score_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in
                      ("status", "centers", "valid_fraction_by_scale", "all_scores_finite")},
                     indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--centers", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--chunk-size", type=int, default=8)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
