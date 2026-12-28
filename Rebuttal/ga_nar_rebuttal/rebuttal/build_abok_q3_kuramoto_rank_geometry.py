"""Build Kuramoto projector-rank variants from the already measured moment."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from rebuttal.run_abok_q3_kuramoto_symmetric_calibration import sha


def run(root: Path, config_path: Path, out: Path) -> dict:
    root, config_path, out = (p.resolve() for p in (root, config_path, out))
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "ABOK_Q3_KURAMOTO_RANK_SENSITIVITY_V1" or
            config["candidate_ranks"] != [3, 8, 16] or
            config["train_seeds"] != [0, 1, 2] or
            config["test_used_for_selection"] or
            config["eligible_for_original_q3_table"]):
        raise ValueError("Rank sensitivity lock differs")
    source_path = (root / config["source_geometry"]).resolve()
    source = json.loads(source_path.read_text())
    moment = np.asarray(source["moment"])
    original = np.asarray(source["projector"])
    started = time.perf_counter()
    eigenvalues, eigenvectors = np.linalg.eigh((moment + moment.T) / 2)
    original_replay = eigenvectors[:, -config["original_rank"]:] @ (
        eigenvectors[:, -config["original_rank"]:].T)
    if not np.allclose(original_replay, original, rtol=0, atol=1e-10):
        raise ValueError("Moment does not reconstruct archived projector")
    out.mkdir(parents=True, exist_ok=True)
    variants = []
    for rank in config["candidate_ranks"]:
        vectors = eigenvectors[:, -rank:]
        projector = vectors @ vectors.T
        variant = dict(source)
        variant.update({"rank": rank, "projector": projector.tolist(),
                        "rank_sensitivity_protocol": config["protocol_id"],
                        "source_geometry_sha256": sha(source_path),
                        "moment_reused_without_new_physical_calls": True})
        path = out / f"rank{rank}.json"
        path.write_text(json.dumps(variant, separators=(",", ":")) + "\n")
        variants.append({"rank": rank, "geometry_path": str(path),
                         "geometry_sha256": sha(path),
                         "projector_trace": float(np.trace(projector))})
    report = {"status": "PASS_KURAMOTO_ARCHIVED_MOMENT_RANK_VARIANTS",
              "variants": variants,
              "extra_projector_eigendecomposition_sec": time.perf_counter() - started,
              "new_physical_calls": 0,
              "test_used_for_selection": False,
              "source_sha256": {"config": sha(config_path),
                                "geometry": sha(source_path),
                                "code": sha(Path(__file__))}}
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("root", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.root, args.config, args.out), indent=2))


if __name__ == "__main__":
    main()
