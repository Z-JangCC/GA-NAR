"""Build revised train-only rho/pi targets from the verified V13 response bank."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(root: Path, output: Path) -> dict:
    bank_path = root / "rebuttal_runs/E04J_IEEE_ALLOCATION_HUTCH_V3_1024CENTERS/response_bank.npz"
    dataset_path = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    gate_path = root / "rebuttal_runs/E04J_IEEE_ALLOCATION_HUTCH_V3_1024CENTERS/summary.json"
    if output.exists():
        raise FileExistsError(output)
    with np.load(bank_path, allow_pickle=False) as bank:
        raw = bank["raw_allocation"]
        centers = bank["centers"]
        center_indices = bank["center_indices"].astype(int)
    with np.load(dataset_path, allow_pickle=False) as dataset:
        train = dataset["train"].astype(int)
    if raw.shape != (1024, 8, 1024) or not np.isfinite(raw).all() or not np.isin(center_indices, train).all():
        raise ValueError("V13 allocation bank is incomplete or not train-only")
    # Four dominant and four complementary directions; first/second probe
    # halves provide the independently estimated targets used by the gate.
    half = raw.shape[-1] // 2
    dominant = raw[:, :4].mean(axis=(1, 2))
    complement = raw[:, 4:].mean(axis=(1, 2))
    total = dominant + complement
    rho_normalizer = float(np.mean(total))
    rho = total / (total + rho_normalizer)
    pi = np.stack((dominant / total, complement / total), axis=1)
    if not np.isfinite(rho).all() or not np.isfinite(pi).all():
        raise ValueError("nonfinite revised targets")
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, center_indices=center_indices, centers=centers,
                        rho=rho, pi=pi, projector=np.asarray(json.loads(
                            (root / "data_store/geometry/ieee118_acpf_v2/geometry.json").read_text())["projector"]),
                        rho_normalizer=np.asarray(rho_normalizer),
                        source_hutchinson_probes=np.asarray(1024))
    report = {"status": "GYPJ_V14_REVISED_TRAIN_ONLY_TARGETS_BUILT_NOT_SUBMITTED_GATE",
              "centers": len(centers), "rank": 5, "hutchinson_probes": 1024,
              "rho_sample_sd": float(np.std(rho, ddof=1)),
              "pi_dominant_sample_sd": float(np.std(pi[:, 0], ddof=1)),
              "pi_dominant_min": float(pi[:, 0].min()),
              "pi_dominant_max": float(pi[:, 0].max()),
              "train_only": True, "test_data_used": False,
              "geometry_gate_certified": False,
              "source_hashes": {"bank": sha(bank_path), "dataset": sha(dataset_path),
                                "gate": sha(gate_path), "targets": sha(output)},
              "claim_boundary": "Revised exploratory rho/pi targets from independent 1024-probe train-only allocation responses; not the submitted Appendix J target protocol."}
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.root.resolve(), args.out.resolve())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
