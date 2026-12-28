"""Create a blocked, deterministic E03 matrix without launching training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


SYSTEMS = {
    "ieee118_acpf": ("relu", "gelu", "swiglu"),
    "kuramoto64": ("relu", "gelu"),
    "nonlinear_heat_fem": ("relu", "softplus"),
}
VARIANTS = ("physics_true", "projector_random", "allocation_uniform", "capacity_only")
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for system, activations in SYSTEMS.items():
        dataset = source / "data_store/processed" / system / "dataset.npz"
        data_manifest = json.loads((dataset.parent / "manifest.json").read_text())
        geometry = source / "data_store/geometry" / system / "geometry.npz"
        geometry_meta = geometry.with_suffix(".json")
        for activation in activations:
            for variant in VARIANTS:
                for seed in SEEDS:
                    rows.append({
                        "experiment_id": "E03", "run_id": f"E03/{system}/{activation}/{variant}/{seed}",
                        "protocol_id": "REBUTTAL_PAPER_FAITHFUL_CANDIDATE",
                        "implementation_id": "rebuttal_eq9_14_structural_candidate_v1",
                        "system": system, "activation": activation, "variant": variant,
                        "model_seed": seed, "geometry_seed": 11000 + seed,
                        "random_projector_seed": 22000 + seed if variant == "projector_random" else "",
                        "dataset_sha256": sha(dataset), "geometry_sha256": sha(geometry),
                        "geometry_meta_sha256": sha(geometry_meta),
                        "split_sha256": data_manifest["split_hash"], "status": "BLOCKED_G1_SUPERVISION_OR_GATE",
                        "failure_reason": "archived bank fails necessary Appendix J criteria; G1 supervision not certified; IEEE near-constant output retained",
                        "output_path": str(out / "rebuttal_runs" / "E03" / system / activation / variant / str(seed)),
                    })
    path = out / "configs/experiment_matrix.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    random_bank_report = out / "data_store/geometry/ieee118_acpf_v2/random_projector_allocation.json"
    random_bank_status = ("PREPARED_TRAIN_ONLY_NOT_CERTIFIED" if random_bank_report.exists()
                          else "NOT_PREPARED")
    development_lock = out / "configs/development_hyperparameters.json"
    development_status = ("LOCKED_VALIDATION_ONLY" if development_lock.exists()
                           else "NOT_LOCKED")
    manifest = {
        "manifest_id": "E03_prelocked_candidate_v2_invalid_data_protocol",
        "status": "PRELOCKED_INVALID_DATA_PROTOCOL",
        "protocol_id": "REBUTTAL_PAPER_FAITHFUL_CANDIDATE",
        "implementation_id": "rebuttal_eq9_14_structural_candidate_v1",
        "source_root": str(source),
        "source_inventory": str(out / "source_inventory.csv"),
        "source_hashes": {
            "candidate_model": sha(out / "rebuttal/model.py"),
            "candidate_contract": sha(out / "configs/model_contract.json"),
            "manifest_generator": sha(Path(__file__).resolve()),
        },
        "systems": SYSTEMS, "variants": VARIANTS, "seeds": SEEDS,
        "expected_runs": len(rows), "expected_task_formula": "7 settings x 4 variants x 3 seeds",
        "training_budget": {"epochs": 400, "batch_size": 256, "optimizer": "AdamW",
                            "patience": 50, "weight_decay": 1e-5, "lr_min": 1e-5,
                            "lr_max": None, "adapter_scale": None,
                            "beta_temperature": None},
        "test_selection": "test targets are evaluation-only",
        "supervision": {"rho": "NOT_CERTIFIED", "pi": "NOT_CERTIFIED", "beta": "prediction_only"},
        "data_protocol": {"ieee118_acpf": "NEAR_CONSTANT_OUTPUT_COORDINATE_121_RETAINED",
                          "evidence": str(out / "audits/ieee_constant_coordinate.json")},
        "random_projector_allocation_bank": random_bank_status,
        "random_projector_allocation_evidence": str(random_bank_report) if random_bank_report.exists() else None,
        "development_hyperparameters": development_status,
        "development_hyperparameters_evidence": str(development_lock) if development_lock.exists() else None,
        "gate": {"archived_main_bank": "FAIL_NECESSARY_CRITERIA",
                 "new_paper_faithful_bank": "NOT_CERTIFIED",
                 "evidence": str(out / "audits/table3_geometry_binding.csv")},
        "execution_allowed": False,
        "execution_engine_ready": False,
        "block_reason": "archived/new geometry banks fail necessary gate criteria; G1 target supervision is not certified; execution remains disabled despite train-only random-projector allocation and validation-only development locks",
        "matrix_sha256": sha(path),
    }
    (out / "configs/locked_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"runs": len(rows), "matrix": str(path), "manifest": str(out / "configs/locked_manifest.json"),
                      "status": manifest["status"]}, indent=2))


if __name__ == "__main__":
    main()
