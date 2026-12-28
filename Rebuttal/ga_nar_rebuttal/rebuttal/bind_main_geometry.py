"""Bind each submitted Table 3 run to the exact archived geometry bank."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    with args.gate.open(newline="") as stream:
        gate = list(csv.DictReader(stream))
    failed = {system: [row["metric"] for row in gate
                       if row["system"] == system and row["pass"] == "False"]
              for system in SYSTEMS}
    if not all("Q_sub" in metrics for metrics in failed.values()):
        raise ValueError("gate evidence must include a failed Q_sub for every system")
    rows = []
    for system in SYSTEMS:
        dataset = root / "data_store/processed" / system / "dataset.npz"
        geometry = root / "data_store/geometry" / system / "geometry.npz"
        geometry_meta = geometry.with_suffix(".json")
        dataset_sha = digest(dataset)
        geometry_sha = digest(geometry)
        geometry_meta_sha = digest(geometry_meta)
        for activation in ACTIVATIONS:
            for prefix in ("pm", "ganar"):
                for seed in range(3):
                    metrics_path = root / "ganar_lw_independent/results" / system / f"{prefix}_{activation}" / str(seed) / "metrics.json"
                    run = json.loads(metrics_path.read_text())
                    manifest = run["data_manifest"]
                    matches = (manifest["dataset_sha256"] == dataset_sha and
                               manifest["geometry_sha256"] == geometry_sha and
                               manifest["geometry_meta_sha256"] == geometry_meta_sha)
                    if not matches:
                        raise ValueError(f"run asset mismatch: {metrics_path}")
                    rows.append({"system": system, "activation": activation,
                                 "model": f"{prefix}_{activation}", "seed": seed,
                                 "metrics_path": str(metrics_path),
                                 "metrics_sha256": digest(metrics_path),
                                 "dataset_path": str(dataset), "dataset_sha256": dataset_sha,
                                 "geometry_path": str(geometry), "geometry_sha256": geometry_sha,
                                 "geometry_meta_path": str(geometry_meta),
                                 "geometry_meta_sha256": geometry_meta_sha,
                                 "run_asset_hashes_match": matches,
                                 "archived_bank_failed_metrics": ";".join(failed[system]),
                                 "archived_bank_gate": "FAIL_NECESSARY_CRITERIA",
                                 "new_paper_faithful_gate": "NOT_CERTIFIED"})
    if len(rows) != 108:
        raise ValueError(f"expected 108 Table 3 run rows, found {len(rows)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"table3_runs": len(rows), "all_asset_hashes_match": True,
                      "archived_bank_gate": "FAIL_NECESSARY_CRITERIA",
                      "new_paper_faithful_gate": "NOT_CERTIFIED"}, indent=2))


if __name__ == "__main__":
    main()
