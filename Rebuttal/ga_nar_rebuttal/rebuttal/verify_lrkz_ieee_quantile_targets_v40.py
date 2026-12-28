"""Independently replay V40 train-only quantile-matched random targets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root: Path) -> dict:
    config_path = root / "configs/lrkz_ieee_quantile_random_v40.json"
    summary_path = root / "rebuttal_runs/LRKZ_IEEE_QUANTILE_TARGETS_V40/summary.json"
    target_path = summary_path.with_name("targets.npz")
    config, summary = (json.loads(path.read_text()) for path in (config_path, summary_path))
    if (summary["status"] != "LRKZ_V40_IEEE_TRAIN_ONLY_QUANTILE_MATCHED_RANDOM_TARGETS" or
            summary["centers"] != 1024 or summary["rank"] != 4 or
            summary["random_projectors"] != 3 or
            summary["source_hashes"]["config"] != sha(config_path) or
            summary["source_hashes"]["targets"] != sha(target_path) or
            not summary["train_centers_only"] or summary["test_data_used"]):
        raise ValueError("V40 target summary invalid")
    source_path = root / config["source_targets"]
    source_verification_path = root / config["source_target_verification"]
    dataset_path = root / config["dataset"]
    if (summary["source_hashes"]["source_targets"] != sha(source_path) or
            summary["source_hashes"]["source_verification"] != sha(source_verification_path) or
            summary["source_hashes"]["dataset"] != sha(dataset_path)):
        raise ValueError("V40 target source hashes changed")
    with np.load(source_path, allow_pickle=False) as source:
        original_indices, original_centers, original_rho = (source[key] for key in
                                                           ("center_indices", "centers", "rho"))
        original_pi, original_projectors = source["pi"], source["projectors"]
    with np.load(target_path, allow_pickle=False) as target:
        indices, centers, rho = (target[key] for key in ("center_indices", "centers", "rho"))
        mapped, physical, random, projectors = (target[key] for key in
                                                ("pi_matched", "physical_pi",
                                                 "original_random_pi", "projectors"))
    if (not np.array_equal(indices, original_indices) or
            not np.array_equal(centers, original_centers) or
            not np.array_equal(rho, original_rho) or
            not np.array_equal(physical, original_pi[0]) or
            not np.array_equal(random, original_pi[1:]) or
            not np.array_equal(projectors, original_projectors[1:]) or
            mapped.shape != (3, 1024, 2)):
        raise ValueError("V40 copied source arrays changed")
    for seed in (0, 1, 2):
        order = np.argsort(random[seed, :, 0], kind="stable")
        expected = np.empty(1024)
        expected[order] = np.sort(physical[:, 0])
        if (not np.array_equal(mapped[seed, :, 0], expected) or
                not np.array_equal(np.sort(mapped[seed, :, 0]), np.sort(physical[:, 0])) or
                not np.allclose(mapped[seed].sum(axis=1), 1, rtol=0, atol=1e-12) or
                abs(np.trace(projectors[seed]) - 4) > 1e-10):
            raise ValueError(f"V40 distribution or projector rank mismatch: {seed}")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q = data["q"]
    if (not np.isin(indices, train).all() or np.intersect1d(indices, val).size or
            np.intersect1d(indices, test).size or not np.array_equal(centers, q[indices])):
        raise ValueError("V40 geometry centers are not train-only")
    return {"status": "PASS_LRKZ_V40_TRAIN_ONLY_QUANTILE_RANDOM_TARGETS",
            "centers": 1024, "projectors": 3, "rank": 4,
            "physical_marginal_exactly_matched": True,
            "input_order_follows_random_projector_response": True,
            "train_only": True, "test_data_used": False,
            "original_appendix_j_certified": False,
            "source_hashes": {"config": sha(config_path), "summary": sha(summary_path),
                              "targets": sha(target_path), "source_targets": sha(source_path),
                              "verification_code": sha(Path(__file__))}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.root.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "centers": result["centers"]}, indent=2))


if __name__ == "__main__":
    main()
