"""Bind archived 90%-rank gate assets to all Table 3 Full checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import torch


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(release: Path, archive: Path, output: Path) -> dict:
    with zipfile.ZipFile(archive) as packed:
        archived = json.loads(packed.read("data/geometry_gate_summary.json"))
    archive_rows = {row["system"]: row for row in archived}
    if set(archive_rows) != set(SYSTEMS):
        raise ValueError("archived gate systems differ from Table 3 systems")
    loader_path = release / "ganar_lw_independent/data.py"
    trainer_path = release / "ganar_lw_independent/run_one.py"
    loader_text = loader_path.read_text()
    if ("meta = json.loads(geometry_meta_path.read_text())" not in loader_text or
            'projector = np.asarray(meta["projector"]' not in loader_text or
            "GRG_status" in loader_text):
        raise ValueError("legacy loader geometry behavior differs")
    system_rows = []
    checkpoint_rows = []
    for system in SYSTEMS:
        data_path = release / "data_store/processed" / system / "dataset.npz"
        geometry_path = release / "data_store/geometry" / system / "geometry.npz"
        metadata_path = release / "data_store/geometry" / system / "geometry.json"
        metadata = json.loads(metadata_path.read_text())
        archived_row = archive_rows[system]
        projector = np.asarray(metadata["projector"], dtype=np.float64)
        rank = int(round(float(np.trace(projector))))
        if (metadata["system"] != system or
                metadata["GRG_status"] != archived_row["GRG_status"] or
                metadata["GRG_status"] != "UNRESOLVED" or
                rank != metadata["rank"] or rank != archived_row["rank"] or
                metadata["h_rho"] != archived_row["h_rho"] or
                metadata["h_pi"] != archived_row["h_pi"] or
                not np.allclose(projector @ projector, projector,
                                atol=1e-10, rtol=0) or
                abs(metadata["GRG_metrics"]["projection_error"] -
                    archived_row["projection_error"]) > 1e-10 or
                abs(metadata["GRG_metrics"]["Q_sub"] -
                    archived_row["Q_sub"]) > 1e-10):
            raise ValueError(f"archived gate/projector mismatch: {system}")
        hashes = {"dataset": sha(data_path),
                  "geometry": sha(geometry_path),
                  "metadata": sha(metadata_path)}
        for activation in ACTIVATIONS:
            model_name = "ganar_" + activation
            for seed in SEEDS:
                folder = (release / "ganar_lw_independent/results" /
                          system / model_name / str(seed))
                metric_path = folder / "metrics.json"
                checkpoint_path = folder / "checkpoint.pt"
                metric = json.loads(metric_path.read_text())
                manifest = metric["data_manifest"]
                payload = torch.load(checkpoint_path, map_location="cpu",
                                     weights_only=True)
                state = payload["state_dict"]
                if (manifest["system"] != system or
                        manifest["dataset_sha256"] != hashes["dataset"] or
                        manifest["geometry_sha256"] != hashes["geometry"] or
                        manifest["geometry_meta_sha256"] != hashes["metadata"] or
                        metric["model"] != model_name or metric["seed"] != seed or
                        payload["model"] != model_name or
                        payload["system"] != system or payload["seed"] != seed or
                        not np.allclose(state["projector"].numpy(), projector,
                                        atol=1e-6, rtol=0)):
                    raise ValueError(f"checkpoint does not use archived gate bank: {folder}")
                checkpoint_rows.append({
                    "system": system, "activation": activation,
                    "seed": seed, "rank": rank,
                    "checkpoint_sha256": sha(checkpoint_path),
                    "metrics_sha256": sha(metric_path),
                    "geometry_metadata_sha256": hashes["metadata"],
                    "checkpoint_projector_matches_archived": True,
                    "geometry_resolution_status_at_training":
                        metadata["GRG_status"],
                    "best_epoch": metric["best_epoch"],
                })
        system_rows.append({
            "system": system, "rank": rank,
            "h_rho": metadata["h_rho"], "h_pi": metadata["h_pi"],
            "geometry_resolution_status": metadata["GRG_status"],
            "projection_error": archived_row["projection_error"],
            "split_half_subspace_overlap": archived_row["Q_sub"],
            "checkpoint_count": len(ACTIVATIONS) * len(SEEDS),
            "asset_hashes": hashes,
        })
    if len(checkpoint_rows) != 54:
        raise ValueError("Table 3 Full checkpoint matrix incomplete")
    result = {
        "status": "PASS_LRKZ_ARCHIVED_GATE_TO_TABLE3_54_CHECKPOINT_CHAIN",
        "systems": system_rows, "checkpoints": checkpoint_rows,
        "full_checkpoints": 54,
        "same_archived_geometry_assets_as_table3": True,
        "all_archived_gates_passed": False,
        "source_hashes": {"archive": sha(archive),
                          "loader": sha(loader_path),
                          "trainer": sha(trainer_path),
                          "auditor": sha(Path(__file__))},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("release", "archive", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.release.resolve(), args.archive.resolve(),
                   args.out.resolve())
    print(json.dumps({"status": result["status"],
                      "full_checkpoints": result["full_checkpoints"],
                      "all_archived_gates_passed": result["all_archived_gates_passed"]},
                     indent=2))


if __name__ == "__main__":
    main()
