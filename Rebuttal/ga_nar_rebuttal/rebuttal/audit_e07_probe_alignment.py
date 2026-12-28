"""Check whether archived physical probes align with replayed test samples."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
SOURCE_VARIANTS = {
    "lw_independent": "_analysis/lw_result/GA_NAR_LW_Independent_Release/data_store/probe",
    "non_layerwise": "_analysis/nonlw/GANAR_non_layerwise_reproducibility_release_v1/data_store/probe",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def row_hashes(values: np.ndarray) -> set[str]:
    return {hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()
            for row in values}


def audit(paper_root: Path, main_root: Path) -> dict:
    paper_root, main_root = paper_root.resolve(), main_root.resolve()
    rows = []
    for system in SYSTEMS:
        dataset_path = main_root / "data_store/processed" / system / "dataset.npz"
        with np.load(dataset_path, allow_pickle=False) as data:
            q = data["q"]
            split = {name: data[name].astype(int) for name in ("train", "val", "test")}
        split_hashes = {name: row_hashes(q[indices]) for name, indices in split.items()}
        probe_hashes = []
        for variant, relative in SOURCE_VARIANTS.items():
            source = paper_root / relative / system
            probe_path, metadata_path = source / "probe.npz", source / "probe.json"
            metadata = json.loads(metadata_path.read_text())
            with np.load(probe_path, allow_pickle=False) as probe:
                q_probe = probe["q"]
                keys = sorted(probe.files)
            hash_q = hashlib.sha256(np.ascontiguousarray(q_probe).tobytes()).hexdigest()
            if (metadata["probe_hash"] != hash_q or metadata["n_raw"] != len(q_probe) or
                    q_probe.shape[1] != q.shape[1]):
                raise ValueError(f"archived probe metadata disagrees with arrays: {source}")
            own_hashes = row_hashes(q_probe)
            overlap = {name: len(own_hashes & hashes) for name, hashes in split_hashes.items()}
            rows.append({"system": system, "source_variant": variant,
                         "probe_npz": str(probe_path), "probe_npz_sha256": sha(probe_path),
                         "probe_metadata": str(metadata_path),
                         "probe_metadata_sha256": sha(metadata_path),
                         "dataset": str(dataset_path), "dataset_sha256": sha(dataset_path),
                         "probe_q_sha256": hash_q, "probe_rows": len(q_probe),
                         "unique_probe_rows": len(own_hashes),
                         "probe_keys": keys,
                         "exact_overlap_train": overlap["train"],
                         "exact_overlap_val": overlap["val"],
                         "exact_overlap_test": overlap["test"],
                         "has_test_index": "test_index" in keys,
                         "status": "INDEPENDENT_PROBE_NO_REPLAY_TEST_ID_ALIGNMENT"})
            probe_hashes.append(sha(probe_path))
        if len(set(probe_hashes)) != 1:
            raise ValueError(f"two archived probe copies differ: {system}")
    if any(row["exact_overlap_test"] or row["has_test_index"] for row in rows):
        raise ValueError("a probe unexpectedly aligns to replay test samples")
    return {"status": "NO_DIRECT_PHYSICAL_RESPONSE_STRATA_FROM_ARCHIVED_PROBES",
            "source_rows": rows, "systems": len(SYSTEMS),
            "archived_probe_copies": len(rows),
            "copies_byte_identical_per_system": True,
            "all_exact_overlap_test_zero": True,
            "all_probe_test_index_absent": True,
            "e07_existing_strata": "TRAIN_DEFINED_INPUT_NORM_PROXY_ONLY",
            "reason": "Probe q rows are independently sampled and have no replay test IDs; joining their response scores to test predictions would fabricate correspondence.",
            "next_valid_route": "A new, explicitly exploratory test-response computation would require a train-only frozen threshold and separate protocol; it cannot certify the failed geometry gate."}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-root", type=Path, required=True)
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.paper_root, args.main_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "systems", "archived_probe_copies",
        "copies_byte_identical_per_system", "all_exact_overlap_test_zero",
        "all_probe_test_index_absent")}, indent=2))


if __name__ == "__main__":
    main()
