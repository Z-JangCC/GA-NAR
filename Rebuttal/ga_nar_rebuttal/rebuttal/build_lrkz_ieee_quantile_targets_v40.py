"""Make train-only random-projector allocation targets distribution-matched."""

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


def quantile_map(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    order = np.argsort(source, kind="stable")
    mapped = np.empty_like(source)
    mapped[order] = np.sort(reference)
    return mapped


def build(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_QUANTILE_MATCHED_RANDOM_CONTROL_V40" or
            config["status"] != "LOCKED_BEFORE_V40_TARGET_CONSTRUCTION" or
            config["center_count"] != 1024 or config["expected_rank"] != 4 or
            config["variant"] != "random_quantile_matched" or
            config["activations"] != ["relu", "gelu", "silu", "mish", "softplus", "swiglu"] or
            config["seeds"] != [0, 1, 2] or
            not config["target_centers_train_only"] or
            config["test_used_for_target_construction_or_selection"] or
            not config["new_holdout_required_after_checkpoint_freeze"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V40 distribution-matched target protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V40 target output exists: {output}")
    source_path = root / config["source_targets"]
    source_verification_path = root / config["source_target_verification"]
    source_verification = json.loads(source_verification_path.read_text())
    if (source_verification["status"] != "PASS_LRKZ_V34_REVISED_GATE_IEEE_PHYSICAL_RANDOM_TARGETS" or
            source_verification["source_hashes"]["targets"] != sha(source_path) or
            not source_verification["train_only"]):
        raise ValueError("V40 source target bank changed or is not train-only")
    with np.load(source_path, allow_pickle=False) as bank:
        indices, centers, rho = (bank[key] for key in
                                 ("center_indices", "centers", "rho"))
        physical_pi = bank["pi"][0]
        original_random_pi = bank["pi"][1:]
        projectors = bank["projectors"][1:]
    if (len(indices) != 1024 or physical_pi.shape != (1024, 2) or
            original_random_pi.shape != (3, 1024, 2) or projectors.shape[0] != 3):
        raise ValueError("V40 source arrays invalid")
    mapped = []
    correlations = []
    for seed in config["seeds"]:
        dominant = quantile_map(original_random_pi[seed, :, 0], physical_pi[:, 0])
        pi = np.stack((dominant, 1 - dominant), axis=1)
        if (not np.array_equal(np.sort(pi[:, 0]), np.sort(physical_pi[:, 0])) or
                not np.allclose(pi.sum(axis=1), 1, rtol=0, atol=1e-12) or
                not np.isfinite(pi).all() or
                abs(np.trace(projectors[seed]) - 4) > 1e-10):
            raise ValueError(f"V40 quantile mapping or rank invalid: {seed}")
        mapped.append(pi)
        correlations.append(float(np.corrcoef(pi[:, 0], physical_pi[:, 0])[0, 1]))
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        train, val, test = (data[key].astype(int) for key in ("train", "val", "test"))
        q = data["q"]
    if (not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            not np.array_equal(centers, q[indices])):
        raise ValueError("V40 geometry centers are not train-only")
    output.mkdir(parents=True, exist_ok=True)
    path = output / "targets.npz"
    np.savez_compressed(path, center_indices=indices, centers=centers,
                        rho=rho, pi_matched=np.stack(mapped),
                        physical_pi=physical_pi,
                        original_random_pi=original_random_pi,
                        projectors=projectors)
    report = {
        "status": "LRKZ_V40_IEEE_TRAIN_ONLY_QUANTILE_MATCHED_RANDOM_TARGETS",
        "centers": len(indices), "rank": 4, "random_projectors": 3,
        "physical_pi_dominant_sd": float(physical_pi[:, 0].std(ddof=1)),
        "mapped_pi_dominant_sd": [float(item[:, 0].std(ddof=1)) for item in mapped],
        "mapped_to_physical_center_correlation": correlations,
        "train_centers_only": True,
        "test_data_used": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "dataset": sha(dataset_path),
                          "source_targets": sha(source_path),
                          "source_verification": sha(source_verification_path),
                          "targets": sha(path), "code": sha(Path(__file__))},
        "claim_boundary": "Additional nonphysical distribution-matched control. Its random projector is rank-matched and its pi target has exactly the physical training marginal but a different input ordering; it is not the original random-projector physical-allocation control."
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
                      ("status", "centers", "rank", "physical_pi_dominant_sd",
                       "mapped_pi_dominant_sd")}, indent=2))


if __name__ == "__main__":
    main()
