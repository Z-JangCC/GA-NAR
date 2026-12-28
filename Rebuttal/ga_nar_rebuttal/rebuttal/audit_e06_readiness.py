"""Audit existing comparator assets against the planned fair E06 matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


SETTINGS = (("ieee118_acpf", "relu"), ("kuramoto64", "relu"),
            ("nonlinear_heat_fem", "softplus"))
VARIANTS = ("pm", "capacity", "generic_geometry", "ganar")


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(workspace: Path, main_release: Path, h7_release: Path,
          fno_verification: Path, output: Path) -> dict:
    workspace, main_release, h7_release = (workspace.resolve(), main_release.resolve(),
                                           h7_release.resolve())
    fno = json.loads(fno_verification.read_text())
    if fno["status"] != "PASS_THREE_FNO_CHECKPOINT_VECTOR_REPLAYS" or fno["runs"] != 3:
        raise ValueError("the historical FNO vector replay is not verified")
    h7_verify_path = workspace / "Rebuttal/ga_nar_rebuttal/audits/h7_replay_verification.json"
    h7_verify = json.loads(h7_verify_path.read_text())
    if h7_verify["status"] != "PASS" or h7_verify["runs"] != 84:
        raise ValueError("H7 full checkpoint replay is not verified")
    h7_seed_csv = h7_release / "ganar_lw_independent/results/final_ga_ablation_per_seed.csv"
    with h7_seed_csv.open(newline="") as stream:
        source_seeds = list(csv.DictReader(stream))
    if len(source_seeds) != 84:
        raise ValueError("H7 seven-setting source seed matrix incomplete")
    rows = []
    settings = []
    h7_protocol_hash = None
    for system, activation in SETTINGS:
        main_dataset = main_release / "data_store/processed" / system / "dataset.npz"
        h7_dataset = h7_release / "data_store/processed" / system / "dataset.npz"
        if sha(main_dataset) != sha(h7_dataset):
            raise ValueError(f"H7 and main dataset differ: {system}")
        for seed in (0, 1, 2):
            for variant in VARIANTS:
                model = f"{variant}_{activation}"
                run = h7_release / "ganar_lw_independent/results" / system / model / str(seed)
                metrics_path, checkpoint = run / "metrics.json", run / "checkpoint.pt"
                metrics = json.loads(metrics_path.read_text())
                if (metrics["system"], metrics["model"], metrics["seed"], metrics["status"]) != (
                        system, model, seed, "completed"):
                    raise ValueError(f"H7 comparator run metadata differs: {run}")
                if (metrics["data_manifest"]["dataset_sha256"] != sha(h7_dataset) or
                        not 1 <= metrics["epochs_completed"] <= 400 or
                        metrics["train_order_namespace"] != "formal_common" or
                        metrics["protocol"] != "ganar-lw-independent-v1"):
                    raise ValueError(f"H7 comparator run uses a different dataset/budget: {run}")
                if h7_protocol_hash is None:
                    h7_protocol_hash = metrics["protocol_hash"]
                elif h7_protocol_hash != metrics["protocol_hash"]:
                    raise ValueError("H7 comparator protocol hashes differ")
                rows.append({"system": system, "activation": activation, "variant": variant,
                             "seed": seed, "protocol": "LEGACY_H7_ANCHOR_ONLY",
                             "protocol_hash": metrics["protocol_hash"],
                             "dataset_sha256": sha(h7_dataset),
                             "metrics_sha256": sha(metrics_path),
                             "checkpoint_sha256": sha(checkpoint),
                             "parameter_count": metrics["parameter_count"],
                             "total_parameter_count": metrics["total_parameter_count"],
                             "epochs_completed": metrics["epochs_completed"],
                             "declared_epoch_cap": 400,
                             "training_wall_sec": metrics["wall_time"],
                             "input_information": ("legacy fixed geometry descriptors" if variant in
                                                   ("generic_geometry", "ganar") else "parameter input"),
                             "replay_status": "H7_COHORT_CHECKPOINT_REPLAY_VERIFIED",
                             "e06_fairness_status": "NOT_PAPER_FAITHFUL_G1_G2_BLOCKED"})
        at_setting = [row for row in rows if row["system"] == system and
                      row["activation"] == activation]
        by_variant = {variant: [row for row in at_setting if row["variant"] == variant]
                      for variant in VARIANTS}
        parameters = {variant: by_variant[variant][0]["parameter_count"]
                      for variant in VARIANTS}
        if any(len(by_variant[variant]) != 3 or
               len({row["parameter_count"] for row in by_variant[variant]}) != 1
               for variant in VARIANTS):
            raise ValueError(f"H7 representative setting has missing seeds/capacity: {system}/{activation}")
        settings.append({"system": system, "activation": activation,
                         "legacy_h7_seed_rows": len(at_setting),
                         "dataset_sha256": sha(h7_dataset),
                         "parameter_count_by_variant": parameters,
                         "capacity_vs_full_parameter_gap_fraction":
                             (parameters["capacity"] - parameters["ganar"]) /
                             parameters["ganar"],
                         "generic_vs_full_parameter_gap_fraction":
                             (parameters["generic_geometry"] - parameters["ganar"]) /
                             parameters["ganar"],
                         "operator_baseline_same_protocol": False})
    fno_source = workspace / "outputs/nonlinear_heat_fem/fno"
    fno_source_metrics = [json.loads((fno_source / str(seed) / "metrics.json").read_text())
                          for seed in (0, 1, 2)]
    if any(item["fno_parameter_count"] != 4219649 or
           item["protocol"] != "ganar-optimized-final-v1" or
           item["train"]["epochs_completed"] != 400 for item in fno_source_metrics):
        raise ValueError("historical Heat FNO metadata changed")
    if fno["dataset_sha256"] != settings[-1]["dataset_sha256"]:
        raise ValueError("historical Heat FNO does not share the processed dataset")
    readiness = {"status": "E06_ASSETS_AUDITED_SAME_PROTOCOL_TRAINING_PENDING",
                 "representative_settings": settings,
                 "h7_representative_checkpoint_rows": len(rows),
                 "h7_protocol_hash": h7_protocol_hash,
                 "historical_heat_fno": {
                     "checkpoint_seeds": [0, 1, 2],
                     "checkpoint_replay_verified": True,
                     "dataset_sha256": fno["dataset_sha256"],
                     "protocol": "ganar-optimized-final-v1",
                     "real_parameter_count": 4219649,
                     "input_representation": "analytic Heat source field plus grid coordinates",
                     "comparison_to_main_fair": False,
                     "reasons": ["different training protocol and validation history",
                                 "larger and unmatched parameter count",
                                 "analytic physical source field is an additional input transform",
                                 "only Heat has archived FNO checkpoints"]},
                 "derivative_informed_same_protocol_checkpoint_found": False,
                 "full_paper_faithful_e06_result": False,
                 "same_protocol_comparison": False,
                 "source_hashes": {"h7_seed_csv": sha(h7_seed_csv),
                                   "h7_replay_verification": sha(h7_verify_path),
                                   "fno_vector_verification": sha(fno_verification),
                                   "fno_code": sha(workspace / "ganar/models/fno.py")},
                 "claim_boundary": "These are existing legacy controls and a separate historical FNO replay; no fair paper-faithful E06 ranking or SOTA claim is available."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    readiness["representative_rows_sha256"] = sha(output.with_suffix(".csv"))
    output.write_text(json.dumps(readiness, indent=2) + "\n")
    return readiness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--main-release", type=Path, required=True)
    parser.add_argument("--h7-release", type=Path, required=True)
    parser.add_argument("--fno-verification", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.workspace, args.main_release, args.h7_release,
                   args.fno_verification, args.out)
    print(json.dumps({"status": result["status"],
                      "h7_representative_checkpoint_rows": result["h7_representative_checkpoint_rows"],
                      "historical_heat_fno": result["historical_heat_fno"],
                      "same_protocol_comparison": result["same_protocol_comparison"]}, indent=2))


if __name__ == "__main__":
    main()
