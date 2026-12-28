"""Inventory historical geometry banks for genuine E04-R resampling evidence."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def discover(roots: list[Path], workspace: Path) -> list[Path]:
    found = []
    rebuttal = (workspace / "Rebuttal").resolve()
    for root in roots:
        for path in root.resolve().rglob("geometry.npz"):
            if rebuttal in path.parents:
                continue
            if (path.parent.name in SYSTEMS and path.parent.parent.name == "geometry" and
                    path.parent.parent.parent.name == "data_store"):
                found.append(path)
    return sorted(set(found))


def audit(roots: list[Path], workspace: Path) -> dict:
    paths = discover(roots, workspace)
    rows = []
    for path in paths:
        system = path.parent.name
        data_store = path.parent.parent.parent
        dataset = data_store / "processed" / system / "dataset.npz"
        meta_path = path.with_suffix(".json")
        if not dataset.exists() or not meta_path.exists():
            rows.append({"system": system, "geometry_path": str(path),
                         "status": "INCOMPLETE_DATASET_OR_METADATA"})
            continue
        meta = json.loads(meta_path.read_text())
        with np.load(path, allow_pickle=False) as bank, np.load(dataset, allow_pickle=False) as data:
            centers = bank["centers"]
            q = data["q"]
            train = data["train"].astype(int)
            test = data["test"].astype(int)
        if centers.ndim != 2 or centers.shape[1] != q.shape[1]:
            raise ValueError(f"incompatible geometry center shape: {path}")
        train_rows = {np.ascontiguousarray(row).tobytes() for row in q[train]}
        test_rows = {np.ascontiguousarray(row).tobytes() for row in q[test]}
        center_rows = [np.ascontiguousarray(row).tobytes() for row in centers]
        source_release = str(data_store.parent)
        rows.append({"system": system, "source_release": source_release,
                     "geometry_path": str(path), "geometry_sha256": sha(path),
                     "geometry_meta_sha256": sha(meta_path),
                     "dataset_path": str(dataset), "dataset_sha256": sha(dataset),
                     "protocol_hash": meta.get("protocol_hash"),
                     "n_geo": len(centers), "center_order_sha256": array_sha(centers),
                     "center_set_sha256": hashlib.sha256(b"".join(sorted(center_rows))).hexdigest(),
                     "unique_center_rows": len(set(center_rows)),
                     "centers_in_train": sum(row in train_rows for row in center_rows),
                     "centers_in_test": sum(row in test_rows for row in center_rows),
                     "rank": meta.get("rank"), "h_rho": meta.get("h_rho"),
                     "h_pi": meta.get("h_pi"),
                     "registered_center_seed": meta.get("center_seed"),
                     "status": "HASHED_HISTORICAL_BANK"})
    by_system = {}
    for system in SYSTEMS:
        system_rows = [row for row in rows if row["system"] == system and
                       row["status"] == "HASHED_HISTORICAL_BANK"]
        compatible = defaultdict(list)
        for row in system_rows:
            key = (row["dataset_sha256"], row["protocol_hash"], row["n_geo"])
            compatible[key].append(row)
        cohorts = []
        for key, members in compatible.items():
            cohorts.append({"dataset_sha256": key[0], "protocol_hash": key[1],
                            "n_geo": key[2], "archive_copies": len(members),
                            "distinct_center_sets": len({row["center_set_sha256"] for row in members}),
                            "distinct_geometry_files": len({row["geometry_sha256"] for row in members}),
                            "registered_center_seeds": sorted({row["registered_center_seed"]
                                                                 for row in members if row["registered_center_seed"] is not None})})
        by_system[system] = {"archive_copies": len(system_rows),
                             "compatible_cohorts": sorted(cohorts, key=lambda row: (-row["archive_copies"], row["dataset_sha256"])),
                             "qualifying_resampled_cohorts": sum(
                                 cohort["distinct_center_sets"] >= 2 and
                                 len(cohort["registered_center_seeds"]) >= 2
                                 for cohort in cohorts)}
    return {"status": "HISTORICAL_BANK_INVENTORY_NOT_MODEL_LEVEL_E04_R",
            "systems": by_system, "rows": rows,
            "geometry_assets_examined": len(rows),
            "model_level_resampling_result": False,
            "reuse_rule": "Distinct paths or file hashes do not establish independent center resampling. A qualifying cohort needs the same dataset/protocol/center count, at least two center sets, and registered independent center seeds.",
            "source_roots": [str(root.resolve()) for root in roots]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--paper-root", type=Path, required=True)
    parser.add_argument("--implicit-root", type=Path, required=True)
    parser.add_argument("--nonlinear-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    roots = [args.workspace, args.paper_root, args.implicit_root, args.nonlinear_root]
    report = audit(roots, args.workspace)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"],
                      "geometry_assets_examined": report["geometry_assets_examined"],
                      "by_system": {system: {"archive_copies": item["archive_copies"],
                                             "qualifying_resampled_cohorts": item["qualifying_resampled_cohorts"]}
                                    for system, item in report["systems"].items()}}, indent=2))


if __name__ == "__main__":
    main()
