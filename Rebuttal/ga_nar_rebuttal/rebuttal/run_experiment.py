"""Validate the E03 matrix and enforce its execution gates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_split_and_centers(dataset: Path, geometry: Path) -> list[str]:
    errors = []
    with np.load(dataset) as raw, np.load(geometry) as bank:
        train = raw["train"].astype(int)
        validation = raw["val"].astype(int)
        test = raw["test"].astype(int)
        n = len(raw["q"])
        all_ids = np.concatenate((train, validation, test))
        if len(all_ids) != n or len(np.unique(all_ids)) != n or \
           np.any(all_ids < 0) or np.any(all_ids >= n):
            errors.append("train/val/test are not a disjoint complete partition")
        for key, mean_key, scale_key in (("q", "q_mean", "q_scale"),
                                         ("z", "z_mean", "z_scale")):
            train_values = raw[key][train]
            mean = train_values.mean(axis=0)
            scale = np.where(train_values.std(axis=0) > 0,
                             train_values.std(axis=0), 1.0)
            if not np.allclose(mean, raw[mean_key], rtol=1e-10, atol=1e-10):
                errors.append(f"{mean_key} is not train-only")
            if not np.allclose(scale, raw[scale_key], rtol=1e-10, atol=1e-10):
                errors.append(f"{scale_key} is not train-only")
            if key == "z":
                span = np.ptp(train_values, axis=0)
                near_constant = np.flatnonzero(span < 1e-12 * np.maximum(1.0, np.abs(mean)))
                if len(near_constant):
                    errors.append(f"near-constant retained output coordinates {near_constant.tolist()}")
        centers = bank["centers"]
        train_rows = {row.tobytes() for row in np.ascontiguousarray(raw["q"][train])}
        center_rows = [row.tobytes() for row in np.ascontiguousarray(centers)]
        if any(row not in train_rows for row in center_rows):
            errors.append("geometry centers include non-train or unknown inputs")
        if len(center_rows) != len(set(center_rows)):
            errors.append("geometry centers contain duplicate inputs")
    return errors


def inspect(matrix_path: Path, manifest_path: Path, experiment: str) -> dict:
    manifest = json.loads(manifest_path.read_text())
    rows = read_csv(matrix_path)
    source = Path(manifest["source_root"])
    workspace = manifest_path.parent.parent.resolve()
    expected_output_root = workspace / "rebuttal_runs" / experiment
    errors = []
    missing = []
    mismatches = []
    assets = {}
    for row in rows:
        system = row["system"]
        if system not in assets:
            folder = source / "data_store"
            assets[system] = {
                "dataset": folder / "processed" / system / "dataset.npz",
                "geometry": folder / "geometry" / system / "geometry.npz",
                "geometry_meta": folder / "geometry" / system / "geometry.json",
                "split_manifest": folder / "processed" / system / "manifest.json",
            }
    hashes = {}
    data_integrity = {}
    for system, paths in assets.items():
        for kind, path in paths.items():
            if not path.is_file():
                missing.append(str(path))
            elif kind != "split_manifest":
                hashes[(system, kind)] = sha(path)
        if paths["dataset"].is_file() and paths["geometry"].is_file():
            data_integrity[system] = check_split_and_centers(paths["dataset"], paths["geometry"])
            errors.extend(f"{system}: {message}" for message in data_integrity[system])
    for name, relative in (("candidate_model", "rebuttal/model.py"),
                           ("candidate_contract", "configs/model_contract.json"),
                           ("manifest_generator", "rebuttal/prepare_manifest.py")):
        path = workspace / relative
        if not path.is_file():
            missing.append(str(path))
        elif sha(path) != manifest["source_hashes"][name]:
            mismatches.append(f"{name}: {path}")
    if sha(matrix_path) != manifest["matrix_sha256"]:
        mismatches.append(f"matrix_sha256: {matrix_path}")
    if len(rows) != manifest["expected_runs"]:
        errors.append(f"expected {manifest['expected_runs']} rows, found {len(rows)}")
    expected = {(system, activation, variant, str(seed))
                for system, activations in manifest["systems"].items()
                for activation in activations
                for variant in manifest["variants"]
                for seed in manifest["seeds"]}
    actual = [(row["system"], row["activation"], row["variant"], row["model_seed"])
              for row in rows]
    if set(actual) != expected or len(actual) != len(set(actual)):
        errors.append("matrix does not equal the declared system/activation/variant/seed product")
    if any(row["experiment_id"] != experiment for row in rows):
        errors.append("matrix contains another experiment ID")
    if any(row["protocol_id"] != manifest["protocol_id"] or
           row["implementation_id"] != manifest["implementation_id"] for row in rows):
        errors.append("row protocol or implementation differs from manifest")
    reuse = []
    for row in rows:
        system = row["system"]
        for field, kind in (("dataset_sha256", "dataset"),
                            ("geometry_sha256", "geometry"),
                            ("geometry_meta_sha256", "geometry_meta")):
            actual_hash = hashes.get((system, kind))
            if actual_hash is not None and row[field] != actual_hash:
                mismatches.append(f"{row['run_id']} {field}")
        split = assets[system]["split_manifest"]
        if split.is_file():
            if row["split_sha256"] != json.loads(split.read_text())["split_hash"]:
                mismatches.append(f"{row['run_id']} split_sha256")
        output = Path(row["output_path"]).resolve()
        if not output.is_relative_to(expected_output_root):
            errors.append(f"output outside rebuttal run root: {row['run_id']}")
        if output != expected_output_root / system / row["activation"] / row["variant"] / row["model_seed"]:
            errors.append(f"run ID/output path mismatch: {row['run_id']}")
        if row["run_id"] != f"{experiment}/{system}/{row['activation']}/{row['variant']}/{row['model_seed']}":
            errors.append(f"run ID mismatch: {row['run_id']}")
        if row["status"] != "BLOCKED_G1_SUPERVISION_OR_GATE":
            errors.append(f"unexpected row status: {row['run_id']}")
        metrics = output / "metrics.json"
        artifact = output / "artifact_manifest.json"
        checkpoint = output / "checkpoint.pt"
        predictions = output / "predictions_test.npz"
        can_reuse = False
        if all(path.is_file() for path in (metrics, artifact, checkpoint, predictions)):
            try:
                prior = json.loads(metrics.read_text())
                proof = json.loads(artifact.read_text())
                can_reuse = (prior.get("protocol_id") == manifest["protocol_id"] and
                             prior.get("implementation_id") == manifest["implementation_id"] and
                             prior.get("run_id") == row["run_id"] and
                             prior.get("status") == "PASS" and
                             proof.get("dataset_sha256") == row["dataset_sha256"] and
                             proof.get("geometry_sha256") == row["geometry_sha256"] and
                             proof.get("geometry_meta_sha256") == row["geometry_meta_sha256"] and
                             proof.get("config_sha256") == manifest["matrix_sha256"] and
                             proof.get("code_sha256") == manifest["source_hashes"]["candidate_model"] and
                             proof.get("checkpoint_sha256") == sha(checkpoint) and
                             proof.get("predictions_test_sha256") == sha(predictions))
            except (OSError, ValueError, KeyError):
                can_reuse = False
        reuse.append({"run_id": row["run_id"], "eligible": can_reuse,
                      "reason": "exact protocol/config/assets/status match" if can_reuse else
                      "no complete same-protocol verified checkpoint and prediction vectors"})
    blocked = []
    if manifest["status"] != "LOCKED_PASS":
        blocked.append(f"manifest status is {manifest['status']}")
    if manifest.get("execution_allowed") is not True:
        blocked.append("execution_allowed is false")
    if manifest.get("execution_engine_ready") is not True:
        blocked.append("execution engine is not implemented")
    if manifest.get("gate", {}).get("new_paper_faithful_bank") != "PASS":
        blocked.append("new paper-faithful geometry bank is not gate-certified")
    if manifest.get("supervision", {}).get("rho") != "CERTIFIED" or \
       manifest.get("supervision", {}).get("pi") != "CERTIFIED":
        blocked.append("rho/pi supervision is not certified")
    if manifest.get("random_projector_allocation_bank") != "CERTIFIED":
        blocked.append("random-projector allocation bank is not prepared and certified")
    for field in ("lr_max", "adapter_scale", "beta_temperature"):
        if manifest["training_budget"].get(field) is None:
            blocked.append(f"{field} is not locked")
    counts = Counter(row["system"] for row in rows)
    report = {
        "experiment_id": experiment,
        "manifest": str(manifest_path), "matrix": str(matrix_path),
        "expected_jobs": manifest["expected_runs"], "listed_jobs": len(rows),
        "jobs_by_system": dict(sorted(counts.items())),
        "missing_assets": sorted(set(missing)),
        "hash_mismatches": sorted(set(mismatches)),
        "matrix_errors": sorted(set(errors)),
        "data_integrity": data_integrity,
        "reusable_jobs": sum(item["eligible"] for item in reuse),
        "reuse_criteria": "same protocol, implementation, run ID, config/code/data/geometry hashes, status PASS, checkpoint and prediction vector hashes",
        "reuse_details": reuse,
        "output_root": str(expected_output_root),
        "blocked_reasons": blocked,
        "status": "INVALID" if missing or mismatches or errors else
                  "BLOCKED_PRECHECK" if blocked else "READY",
        "jobs": [{"run_id": row["run_id"], "output_path": row["output_path"],
                  "status": row["status"]} for row in rows],
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--experiment", default="E03")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    matrix = args.matrix.resolve()
    manifest = (args.manifest or matrix.with_name("locked_manifest.json")).resolve()
    report = inspect(matrix, manifest, args.experiment)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    summary = {key: report[key] for key in (
        "experiment_id", "expected_jobs", "listed_jobs", "jobs_by_system",
        "missing_assets", "hash_mismatches", "matrix_errors",
        "data_integrity", "reusable_jobs", "output_root", "blocked_reasons", "status",
    )}
    if args.report:
        summary["detailed_report"] = str(args.report.resolve())
    print(json.dumps(summary, indent=2))
    if args.execute:
        failure = manifest.parent.parent / "rebuttal_runs" / args.experiment / "preflight" / "failed_run.json"
        failure.parent.mkdir(parents=True, exist_ok=True)
        failure.write_text(json.dumps({"status": report["status"],
                                       "failure_reason": report["blocked_reasons"] or
                                                         report["matrix_errors"] or
                                                         report["hash_mismatches"] or
                                                         ["E03 execution engine has not been implemented"],
                                       "manifest": str(manifest), "matrix": str(matrix),
                                       "subprocess_exit_code": None,
                                       "jobs_started": 0}, indent=2) + "\n")
        print(f"execution refused; no jobs started; audit: {failure}", file=sys.stderr)
        raise SystemExit(2)
    if report["status"] == "INVALID":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
