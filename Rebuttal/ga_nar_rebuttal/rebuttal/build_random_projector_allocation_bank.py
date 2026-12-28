"""Prepare a deterministic train-only random-projector allocation bank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SEED = 20261112


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(score_bank: Path, geometry_meta: Path, output: Path) -> dict:
    score_bank, geometry_meta, output = score_bank.resolve(), geometry_meta.resolve(), output.resolve()
    with np.load(score_bank, allow_pickle=False) as bank:
        scores, directions, valid, centers, center_indices = (bank[key] for key in
                                                               ("scores", "directions", "valid", "centers", "center_indices"))
    meta = json.loads(geometry_meta.read_text())
    rank = int(meta["rank"])
    rng = np.random.default_rng(SEED)
    basis, _ = np.linalg.qr(rng.normal(size=(directions.shape[-1], directions.shape[-1])))
    projector = basis[:, :rank] @ basis[:, :rank].T
    weights = np.einsum("nki,ij,nkj->nk", directions, projector, directions)
    selected = scores[:, 0]
    dominant = np.sum(selected * weights, axis=1) / (np.sum(weights, axis=1) + 1e-30)
    complement = np.sum(selected * (1.0 - weights), axis=1) / (
        np.sum(1.0 - weights, axis=1) + 1e-30)
    allocation = np.stack((dominant, complement), axis=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, allocation=allocation, projector=projector,
                        centers=centers, center_indices=center_indices,
                        valid=valid[:, 0], selected_scale=np.asarray(0.02))
    report = {"status": "PASS_TRAIN_ONLY_RANDOM_PROJECTOR_ALLOCATION_BANK_NOT_PAPER_CLAIM",
              "seed": SEED, "rank": rank, "centers": len(centers),
              "selected_scale": 0.02, "all_valid": bool(valid[:, 0].all()),
              "allocation_finite": bool(np.isfinite(allocation).all()),
              "projector_symmetric": bool(np.allclose(projector, projector.T)),
              "projector_idempotent": bool(np.allclose(projector @ projector, projector, atol=1e-10)),
              "score_bank_sha256": sha(score_bank), "geometry_meta_sha256": sha(geometry_meta),
              "allocation_bank_sha256": sha(output),
              "test_data_used": False, "paper_faithful_result": False,
              "claim_boundary": "Deterministic random-projector allocation control prepared from train-only response scores; no model result or paper-faithful claim."}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-bank", type=Path, required=True)
    parser.add_argument("--geometry-meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.score_bank, args.geometry_meta, args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
