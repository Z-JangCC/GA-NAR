"""Extend the fixed IEEE direction-budget pilot to 1024 train-only centers."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.protocol.rng import scientific_rng
from rebuttal.run_e04j_direction_budget_pilot import chunk, diagnostics


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "E04J_IEEE_V2_TRAIN_DIRECTION_BUDGET_PILOT_V2" or
            config["center_count"] != 1024 or config["reused_center_count"] != 256 or
            config["new_directions_per_center"] != 56 or
            config["nested_direction_budgets"] != [8, 16, 32, 64] or
            config["scale"] != 0.02 or config["test_data_used"]):
        raise ValueError("1024-center direction-budget config changed")
    source_path = root / config["source_bank"]
    dataset_path = root / config["source_dataset"]
    prefix_path = root / config["reused_prefix_bank"]
    prefix_summary_path = root / config["reused_prefix_summary"]
    prefix_summary = json.loads(prefix_summary_path.read_text())
    if (prefix_summary["status"] != "E04J_IEEE_DIRECTION_BUDGET_PILOT_COMPLETE_NOT_CERTIFIED" or
            prefix_summary["source_hashes"]["response_bank"] != sha(prefix_path)):
        raise ValueError("the 256-center direction pilot cannot be reused")
    with np.load(source_path, allow_pickle=False) as source:
        centers = source["centers"][:1024]
        states = source["states"][:1024]
        base_directions = source["directions"][:1024]
        base_raw = source["raw_scores"][:1024, 0]
        base_valid = source["valid"][:1024, 0]
        hutch = source["hutchinson"][:1024]
        indices = source["center_indices"][:1024]
    with np.load(dataset_path, allow_pickle=False) as data:
        train = data["train"].astype(int)
        q_scale, z_scale = data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        if not np.isin(indices, train).all() or not np.array_equal(centers, data["q"][indices]):
            raise ValueError("direction-budget centers are not train-only")
    rng = scientific_rng("sphere_direction", config["direction_namespace"])
    extension = rng.normal(size=(1024, 56, centers.shape[1]))
    extension /= np.linalg.norm(extension, axis=-1, keepdims=True)
    with np.load(prefix_path, allow_pickle=False) as prefix:
        if (not np.array_equal(prefix["center_indices"], indices[:256]) or
                not np.array_equal(prefix["directions"][:, :8], base_directions[:256]) or
                not np.array_equal(prefix["directions"][:, 8:], extension[:256]) or
                not np.array_equal(prefix["raw_scores"][:, :8], base_raw[:256])):
            raise ValueError("reused direction-budget prefix does not match the fixed sequence")
        prefix_raw = prefix["raw_scores"][:, 8:]
        prefix_valid = prefix["valid"][:, 8:]
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("1024-center direction output exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    new_raw = np.full((1024, 56, 8), np.nan)
    new_valid = np.zeros((1024, 56), dtype=bool)
    new_raw[:256] = prefix_raw
    new_valid[:256] = prefix_valid
    tasks = []
    step = config["chunk_size"]
    for start in range(256, 1024, step):
        stop = min(start + step, 1024)
        tasks.append((start, centers[start:stop], states[start:stop], q_scale,
                      z_scale, retained, extension[start:stop], hutch[start:stop],
                      config["scale"]))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, raw, valid = future.result()
            new_raw[start:start + len(raw)] = raw
            new_valid[start:start + len(raw)] = valid
            print(f"direction extension centers {start}:{start + len(raw)} complete", flush=True)
    elapsed = time.perf_counter() - started
    directions = np.concatenate((base_directions, extension), axis=1)
    raw_scores = np.concatenate((base_raw, new_raw), axis=1)
    valid = np.concatenate((base_valid, new_valid), axis=1)
    if not valid.all() or not np.isfinite(raw_scores).all():
        raise ValueError("1024-center direction extension has invalid scores")
    scores = raw_scores.mean(axis=-1)
    bank_path = output / "response_bank.npz"
    np.savez_compressed(bank_path, scores=scores, raw_scores=raw_scores,
                        directions=directions, valid=valid,
                        center_indices=indices, centers=centers)
    rows = diagnostics(scores, directions, valid, config["nested_direction_budgets"])
    report = {"status": "E04J_IEEE_1024_CENTER_64_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED",
              "protocol_id": config["protocol_id"],
              "center_count": 1024, "reused_center_count": 256,
              "direction_budgets": config["nested_direction_budgets"],
              "scale": config["scale"],
              "hutchinson_probes_per_center": hutch.shape[1],
              "new_response_calls": 768 * 56,
              "reused_response_calls": 256 * 56,
              "nominal_new_solver_calls": 768 * 56 * 8,
              "new_wall_sec": elapsed,
              "all_response_valid": True,
              "test_data_used": False,
              "full_appendix_j_certified": False,
              "rows": rows,
              "source_hashes": {"config": sha(config_path), "source_bank": sha(source_path),
                                "dataset": sha(dataset_path),
                                "prefix_summary": sha(prefix_summary_path),
                                "prefix_bank": sha(prefix_path),
                                "response_bank": sha(bank_path),
                                "pilot_code": sha(Path(__file__).with_name("run_e04j_direction_budget_pilot.py")),
                                "code": sha(Path(__file__))},
              "scope": "Nested 8/16/32/64 direction budgets over 1024 frozen train centers. Reuses only the exact 256-center prefix. This remains a new diagnostic protocol, not a full Appendix J certificate."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.config, args.out)
    print(json.dumps({"status": report["status"], "new_wall_sec": report["new_wall_sec"],
                      "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
