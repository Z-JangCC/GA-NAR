"""Build a conservative cost ledger from existing immutable primary runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.source_root.resolve()
    rows = []
    for system in SYSTEMS:
        geometry = root / "data_store/geometry" / system
        processed = root / "data_store/processed" / system
        geometry_json = geometry / "geometry.json"
        geometry_npz = geometry / "geometry.npz"
        data_npz = processed / "dataset.npz"
        data_manifest = json.loads((processed / "manifest.json").read_text())
        for activation in ACTIVATIONS:
            for variant, name in (("baseline", f"pm_{activation}"),
                                  ("legacy_ganar", f"ganar_{activation}")):
                for seed in range(3):
                    metrics_path = root / "ganar_lw_independent/results" / system / name / str(seed) / "metrics.json"
                    checkpoint = metrics_path.with_name("checkpoint.pt")
                    if not metrics_path.exists():
                        continue
                    metrics = json.loads(metrics_path.read_text())
                    rows.append({
                        "protocol_id": "LEGACY_MAIN_RIDGE", "system": system,
                        "activation": activation, "variant": variant, "seed": seed,
                        "dataset_sha256": data_manifest.get("dataset_sha256", ""),
                        "geometry_sha256": metrics.get("data_manifest", {}).get("geometry_sha256", ""),
                        "train_count": metrics.get("data_manifest", {}).get("sizes", {}).get("train"),
                        "geometry_centers": metrics.get("data_manifest", {}).get("sizes", {}).get("geometry"),
                        "training_wall_sec": metrics.get("wall_time"),
                        "best_epoch": metrics.get("best_epoch"),
                        "total_parameters": metrics.get("total_parameter_count"),
                        "trainable_parameters": metrics.get("parameter_count"),
                        "checkpoint_bytes": checkpoint.stat().st_size if checkpoint.exists() else None,
                        "dataset_bytes": data_npz.stat().st_size if data_npz.exists() else None,
                        "geometry_bytes": geometry_npz.stat().st_size if geometry_npz.exists() else None,
                        "geometry_wall_sec": None,
                        "solver_calls": None, "jvp_calls": None,
                        "inference_latency_sec": None,
                        "cache_reuse_sec": None,
                        "status": "MEASURED_PARTIAL_COST_LEDGER",
                        "missing_fields": "geometry_wall_sec;solver_calls;jvp_calls;inference_latency_sec;cache_reuse_sec",
                        "metrics_path": str(metrics_path), "geometry_meta_path": str(geometry_json),
                    })
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"rows": len(rows), "measured_training_wall_rows": sum(r["training_wall_sec"] is not None for r in rows),
                      "solver_calls_missing_rows": sum(r["solver_calls"] is None for r in rows),
                      "status": "PARTIAL_COST_LEDGER"}, indent=2))


if __name__ == "__main__":
    main()
