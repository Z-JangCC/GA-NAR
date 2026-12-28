"""Verify V34 rank-matched projectors and physical allocation targets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from rebuttal.build_lrkz_ieee_revised_targets_v34 import allocation


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_revised_gate_v34.json"
    output = root / "rebuttal_runs/LRKZ_IEEE_REVISED_TARGETS_V34"
    target_path, summary_path = output / "targets.npz", output / "summary.json"
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_V34_REVISED_GATE_IEEE_TRAIN_ONLY_TARGETS" or
            summary["rank"] != 4 or summary["center_count"] != 1024 or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["targets"] != sha(target_path) or
            not summary["revised_source_gate_pass"] or
            summary["original_appendix_j_certified"] or summary["test_data_used"]):
        raise ValueError("V34 target summary invalid")
    source_paths = {key: root / config[key] for key in
                    ("source_gate_summary", "source_gate_verification", "source_global_bank",
                     "source_allocation_bank", "dataset", "gate_config")}
    if any(summary["source_hashes"][key] != sha(path) for key, path in source_paths.items()):
        raise ValueError("V34 physical source changed")
    gate = json.loads(source_paths["source_gate_summary"].read_text())
    verified = json.loads(source_paths["source_gate_verification"].read_text())
    if (not gate["all_numeric_pass"] or not verified["numeric_gate_pass"] or
            gate["rank"] != 4 or verified["rank"] != 4 or
            gate["original_appendix_j_certified"] or verified["original_appendix_j_certified"]):
        raise ValueError("revised source gate did not pass independently")
    with np.load(source_paths["dataset"], allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q = data["q"]
    with np.load(source_paths["source_allocation_bank"], allow_pickle=False) as bank:
        physical_raw = bank["raw_scores"]
        source_indices = bank["center_indices"]
    with np.load(target_path, allow_pickle=False) as target:
        centers, indices = target["centers"], target["center_indices"]
        rho, pi, projectors = target["rho"], target["pi"], target["projectors"]
        random_raw = target["random_raw_scores"]
    if (not np.array_equal(indices, source_indices) or
            not np.isin(indices, train).all() or np.intersect1d(indices, val).size or
            np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices]) or
            projectors.shape != (4, q.shape[1], q.shape[1]) or
            pi.shape != (4, len(indices), 2) or
            random_raw.shape != (3, len(indices), 8, 1024)):
        raise ValueError("V34 train-only target shapes or centers invalid")
    total = q.shape[1] * physical_raw.mean(axis=(1, 2))
    expected_rho = total / (total + total.mean())
    if (not np.allclose(rho, expected_rho, rtol=0, atol=1e-12) or
            not np.allclose(pi[0], allocation(physical_raw, 4, q.shape[1]), rtol=0, atol=1e-12)):
        raise ValueError("V34 physical rho/pi do not replay")
    for index, projector in enumerate(projectors):
        if (not np.allclose(projector, projector.T, rtol=0, atol=1e-10) or
                not np.allclose(projector @ projector, projector, rtol=0, atol=1e-10) or
                abs(np.trace(projector) - 4) > 1e-10 or
                (index and np.array_equal(projector, projectors[0]))):
            raise ValueError(f"V34 projector invalid: {index}")
        if index and not np.allclose(pi[index], allocation(random_raw[index - 1], 4, q.shape[1]),
                                     rtol=0, atol=1e-12):
            raise ValueError(f"V34 random allocation target does not replay: {index}")
    return {
        "status": "PASS_LRKZ_V34_REVISED_GATE_IEEE_PHYSICAL_RANDOM_TARGETS",
        "center_count": len(indices), "rank": 4, "projectors": len(projectors),
        "train_only": True, "random_pi_recomputed_from_physical_responses": True,
        "revised_source_gate_pass": True,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "targets": sha(target_path),
                          "summary": sha(summary_path), "verification_code": sha(Path(__file__))},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "centers": result["center_count"]}, indent=2))


if __name__ == "__main__":
    main()
