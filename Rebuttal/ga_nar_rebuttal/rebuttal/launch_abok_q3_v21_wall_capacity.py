"""Run paired V21-projector legacy correction and 80k-label capacity controls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator


EXPERIMENT = "ABOK_Q3_V21_WALL_CAPACITY_V1"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(workspace: Path, root: Path, config_path: Path, out: Path) -> tuple[dict, Path]:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != EXPERIMENT or config["seeds"] != [0, 1, 2] or
            config["epochs"] != 200 or config["test_used_for_selection"] or
            config["paper_faithful_result"]):
        raise ValueError("V21 wall-capacity protocol changed")
    gate_path = root / config["v21_gate"]
    bank_path = root / config["v21_global_bank"]
    quality_path = root / config["label_quality"]
    labels_path = root / config["labels"]
    gate, quality = json.loads(gate_path.read_text()), json.loads(quality_path.read_text())
    if (gate["status"] != "V21_REVISED_GATE_PASS" or not gate["all_numeric_pass"] or
            gate["source_hashes"]["global_bank"] != sha(bank_path) or
            quality["status"] != "PASS_V21_BUDGET_IEEE_PHYSICAL_LABELS" or
            quality["source_sha256"]["labels"] != sha(labels_path) or
            quality["test_used_for_selection"] or any(quality["split_and_pool_overlaps"].values())):
        raise ValueError("V21 gate or extra-label source is incomplete")
    with np.load(bank_path, allow_pickle=False) as bank:
        scores = bank["raw_scores"].mean(axis=-1)
        directions = bank["directions"]
    moment = np.einsum("nk,nki,nkj->ij", scores, directions, directions) / len(scores)
    projected, _, _ = project_response_operator(moment)
    projector, rank, _ = extract_dominant_response_subspace(projected, mass=.8)
    if rank != gate["rank"] or not np.allclose(projector @ projector, projector, atol=1e-10):
        raise ValueError("V21 projector changed")
    meta_path = out / "v21_projector.json"
    metadata = {"projector": projector.tolist(), "rank": rank,
                "v21_global_bank_sha256": sha(bank_path),
                "v21_gate_sha256": sha(gate_path),
                "claim_boundary": "V21 physical projector in a legacy anchor-only correction. Local rho/pi targets are not used by this predictor."}
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(metadata, indent=2) + "\n"
    if meta_path.exists() and meta_path.read_text() != serialized:
        raise ValueError("Existing V21 projector metadata differs")
    if not meta_path.exists():
        meta_path.write_text(serialized)
    return config, meta_path


def one_job(workspace: Path, root: Path, out: Path, config: dict,
            meta_path: Path, variant: str, seed: int, device: str) -> dict:
    folder = out / "runs" / "ieee118_acpf" / variant / str(seed)
    metrics_path = folder / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text())
        expected_geometry = sha(meta_path) if variant == "legacy_n" else None
        if metrics["geometry_sha256"] != expected_geometry:
            raise ValueError(f"Reused V21 run differs: {variant}/{seed}")
        return {"variant": variant, "seed": seed, "status": "REUSED",
                "metrics_sha256": sha(metrics_path)}
    release = workspace / config["source_release"]
    labels_path = root / config["labels"]
    quality_path = root / config["label_quality"]
    code = f"""
from pathlib import Path
import json
import rebuttal.run_e05_equal_budget_exploratory as runner
original = runner.load_data
variant = {variant!r}
meta_path = Path({str(meta_path)!r})
def bound_data(workspace, system, extra_labels=None, legacy=False, no_geometry=False):
    raw, q_extra, z_extra, meta, dataset_path, geometry_path, extra_path = original(
        workspace, system, extra_labels, legacy=legacy, no_geometry=no_geometry)
    if variant == 'legacy_n':
        meta = json.loads(meta_path.read_text())
        geometry_path = meta_path
    return raw, q_extra, z_extra, meta, dataset_path, geometry_path, extra_path
runner.load_data = bound_data
runner.run(Path({str(workspace)!r}), Path({str(out / 'runs')!r}),
           'ieee118_acpf', variant, {seed}, 200, {device!r},
           extra_labels=Path({str(labels_path)!r}), protocol_id={EXPERIMENT!r},
           label_quality_audit=Path({str(quality_path)!r}))
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(workspace), str(root), str(release)))
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[key] = "1"
    result = subprocess.run([sys.executable, "-c", code], cwd=workspace,
                            env=env, text=True, capture_output=True)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "launcher.log").write_text(result.stdout + "\n" + result.stderr)
    if result.returncode or not metrics_path.exists():
        return {"variant": variant, "seed": seed, "status": "FAILED",
                "returncode": result.returncode, "log": str(folder / "launcher.log")}
    return {"variant": variant, "seed": seed, "status": "COMPLETED",
            "metrics_sha256": sha(metrics_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:1,cuda:5")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    workspace, config_path, out = (path.resolve() for path in
                                   (args.workspace, args.config, args.out))
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    config, meta = prepare(workspace, root, config_path, out)
    jobs = [(variant, seed) for variant in (config["geometry_variant"], config["label_variant"])
            for seed in config["seeds"]]
    devices = [device.strip() for device in args.devices.split(",") if device.strip()]
    if not args.execute:
        print(json.dumps({"status": "DRY_RUN", "jobs": jobs,
                          "devices": devices, "projector_sha256": sha(meta)}, indent=2))
        return
    def queue(device: str, assigned: list[tuple[str, int]]) -> list[dict]:
        rows = []
        for variant, seed in assigned:
            row = one_job(workspace, root, out, config, meta, variant, seed, device)
            rows.append(row)
            print(json.dumps(row, sort_keys=True), flush=True)
        return rows
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(queue, device, jobs[i::len(devices)])
                   for i, device in enumerate(devices)]
        results = [row for future in as_completed(futures) for row in future.result()]
    results.sort(key=lambda row: (row["variant"], row["seed"]))
    failures = [row for row in results if row["status"] == "FAILED"]
    summary = {"status": "COMPLETE" if not failures else "PARTIAL_FAILURE",
               "protocol_id": EXPERIMENT, "jobs": len(jobs),
               "results": results, "failures": failures,
               "test_used_for_selection": False,
               "source_sha256": {"config": sha(config_path),
                                 "labels": sha(root / config["labels"]),
                                 "quality": sha(root / config["label_quality"]),
                                 "v21_projector": sha(meta), "code": sha(Path(__file__))}}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
