"""Extend the frozen 1024-center IEEE bank from 64 to 256 directions."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.protocol.rng import scientific_rng
from rebuttal.run_e04j_direction_budget_pilot import chunk, diagnostics, signal_ratio


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run(root: Path, config_path: Path, output: Path) -> dict:
    root, config_path, output = root.resolve(), config_path.resolve(), output.resolve()
    config = json.loads(config_path.read_text())
    budgets = [64, 128, 192, 256]
    if (config["protocol_id"] != "E04J_IEEE_V2_TRAIN_DIRECTION_BUDGET_PILOT_V3" or
            config["center_count"] != 1024 or
            config["prefix_directions_per_center"] != 64 or
            config["new_directions_per_center"] != 192 or
            config["nested_direction_budgets"] != budgets or
            config["scale"] != 0.02 or config["workers"] != 32 or
            config["chunk_size"] != 8 or config["test_data_used"]):
        raise ValueError("V3 direction-budget protocol changed")
    summary_path = root / config["source_summary"]
    bank_path = root / config["source_bank"]
    state_path = root / config["state_bank"]
    dataset_path = root / config["dataset"]
    prefix_summary = json.loads(summary_path.read_text())
    if (prefix_summary["status"] != "E04J_IEEE_1024_CENTER_64_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED" or
            prefix_summary["source_hashes"]["response_bank"] != sha(bank_path) or
            prefix_summary["test_data_used"] or
            prefix_summary["full_appendix_j_certified"]):
        raise ValueError("V2 prefix is incomplete")
    with np.load(bank_path, allow_pickle=False) as prefix:
        centers, indices, directions, raw = (prefix[key] for key in
                                             ("centers", "center_indices", "directions", "raw_scores"))
        valid = prefix["valid"]
    with np.load(state_path, allow_pickle=False) as state_bank:
        if (not np.array_equal(indices, state_bank["center_indices"]) or
                not np.array_equal(centers, state_bank["centers"]) or
                not np.array_equal(directions[:, :8], state_bank["directions"])):
            raise ValueError("V3 state bank does not match frozen centers and directions")
        states, hutch = state_bank["states"], state_bank["hutchinson"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        train = dataset["train"].astype(int)
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
        if (not np.isin(indices, train).all() or
                not np.array_equal(centers, dataset["q"][indices])):
            raise ValueError("V3 centers are not train-only")
    if (directions.shape != (1024, 64, 99) or raw.shape != (1024, 64, 8) or
            not valid.all() or not np.isfinite(raw).all()):
        raise ValueError("V2 prefix response bank is invalid")
    rng = scientific_rng("sphere_direction", config["direction_namespace"])
    extension = rng.normal(size=(1024, 192, 99))
    extension /= np.linalg.norm(extension, axis=-1, keepdims=True)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("V3 direction output exists; verify before restarting")
    output.mkdir(parents=True, exist_ok=True)
    tasks = []
    for start in range(0, 1024, config["chunk_size"]):
        stop = start + config["chunk_size"]
        tasks.append((start, centers[start:stop], states[start:stop], q_scale,
                      z_scale, retained, extension[start:stop], hutch[start:stop],
                      config["scale"]))
    new_raw = np.full((1024, 192, 8), np.nan)
    new_valid = np.zeros((1024, 192), dtype=bool)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        for future in as_completed(futures):
            start, scores, okay = future.result()
            new_raw[start:start + len(scores)] = scores
            new_valid[start:start + len(scores)] = okay
            print(f"V3 direction responses {start}:{start + len(scores)}", flush=True)
    wall = time.perf_counter() - started
    all_directions = np.concatenate((directions, extension), axis=1)
    all_raw = np.concatenate((raw, new_raw), axis=1)
    all_valid = np.concatenate((valid, new_valid), axis=1)
    if not all_valid.all() or not np.isfinite(all_raw).all():
        raise ValueError("V3 physical responses have missing or nonfinite entries")
    scores = all_raw.mean(axis=-1)
    saved_bank = output / "response_bank.npz"
    np.savez_compressed(saved_bank, scores=scores, raw_scores=all_raw,
                        directions=all_directions, valid=all_valid,
                        center_indices=indices, centers=centers)
    rows = []
    for old in diagnostics(scores, all_directions, all_valid, budgets):
        count = old["directions_per_center"]
        selected = all_raw[:, :count]
        first = 99 * selected[:, :, :4].mean(axis=(1, 2))
        second = 99 * selected[:, :, 4:].mean(axis=(1, 2))
        normalizer = float(np.mean(np.r_[first, second]))
        rho_a = first / (first + normalizer)
        rho_b = second / (second + normalizer)
        rows.append({"directions_per_center": count, "rank": old["rank"],
                     "coverage": old["coverage"], "E_proj": old["E_proj"],
                     "Q_sub": old["Q_sub"], "Q_int": old["Q_int"],
                     "S_rho_independent_hutch": signal_ratio(rho_a, rho_b),
                     "S_rho_independent_hutch_pass": signal_ratio(rho_a, rho_b) >= 2,
                     "E_proj_pass": old["E_proj"] <= 0.25,
                     "Q_sub_pass": old["Q_sub"] >= 0.90})
    report = {"status": "E04J_IEEE_1024_CENTER_256_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED",
              "protocol_id": config["protocol_id"],
              "center_count": 1024, "prefix_directions_per_center": 64,
              "direction_budgets": budgets, "hutchinson_probes_per_center": 8,
              "new_response_calls": 1024 * 192,
              "nominal_new_solver_calls": 1024 * 192 * 8,
              "new_wall_sec": wall, "test_data_used": False,
              "full_appendix_j_certified": False,
              "rows": rows,
              "source_hashes": {"config": sha(config_path),
                                "source_summary": sha(summary_path),
                                "source_bank": sha(bank_path),
                                "state_bank": sha(state_path),
                                "dataset": sha(dataset_path),
                                "response_bank": sha(saved_bank),
                                "score_worker_code": sha(Path(__file__).with_name("run_e04j_direction_budget_pilot.py")),
                                "code": sha(Path(__file__))},
              "scope": "Prospectively fixed 64/128/192/256 directions on the same 1024 train centers, with eight Hutchinson probes shared across directions but split independently for S_rho. E_proj/Q_sub thresholds are unchanged. No allocation S_pi or full Appendix J certification is inferred."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root, args.config, args.out)
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
