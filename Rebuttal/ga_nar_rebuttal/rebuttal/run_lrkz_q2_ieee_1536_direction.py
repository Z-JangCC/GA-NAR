"""Extend V17's IEEE train-only operator bank to 1536 directions."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from ganar.nrgd.dominant_subspace import extract_dominant_response_subspace, project_response_operator
from ganar.protocol.rng import scientific_rng
from rebuttal.run_e04j_direction_budget_pilot import chunk, signal_ratio


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def diagnostics(scores, directions, valid, budgets):
    n, _, d = directions.shape
    half = n // 2
    rows = []
    for count in budgets:
        selected, selected_dirs = scores[:, :count], directions[:, :count]
        moment = np.einsum("nk,nki,nkj->ij", selected, selected_dirs, selected_dirs) / n
        projected, _, _ = project_response_operator(moment)
        _, rank, _ = extract_dominant_response_subspace(projected)
        half_projectors = []
        for part in (slice(0, half), slice(half, n)):
            part_moment = np.einsum("nk,nki,nkj->ij", selected[part], selected_dirs[part], selected_dirs[part]) / half
            _, _, vectors = project_response_operator(part_moment)
            half_projectors.append(vectors[:, :rank] @ vectors[:, :rank].T)
        raw_operator = ((d + 2) * moment / np.trace(moment) - np.eye(d)) / 2
        rho_a = d * selected[:, ::2].mean(axis=1)
        rho_b = d * selected[:, 1::2].mean(axis=1)
        normalizer = float(np.mean(np.r_[rho_a, rho_b]))
        rho_a, rho_b = rho_a / (rho_a + normalizer), rho_b / (rho_b + normalizer)
        rows.append({"directions_per_center": count, "rank": rank,
                     "coverage": float(valid[:, :count].all(axis=1).mean()),
                     "E_proj": float(np.linalg.norm(projected - raw_operator) /
                                      (np.linalg.norm(raw_operator) + 100 * np.finfo(float).eps)),
                     "Q_sub": float(np.trace(half_projectors[0] @ half_projectors[1]) / max(rank, 1)),
                     "Q_int": float(1 - np.mean(np.abs(rho_a - rho_b))),
                     "S_rho": signal_ratio(rho_a, rho_b)})
    return rows


def run(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_Q2_IEEE_1536_DIRECTION_EXTENSION_V18" or
            config["status"] != "LOCKED_BEFORE_1536_DIRECTION_EXTENSION" or
            config["center_count"] != 1024 or config["prefix_directions_per_center"] != 1024 or
            config["extension_directions_per_center"] != 512 or
            config["nested_direction_budgets"] != [512, 1024, 1536] or
            config["scale"] != .02 or config["hutchinson_probes_per_center"] != 8 or
            config["workers"] != 32 or config["test_data_used"] or
            config["appendix_j_certified"] or config["model_training_started"]):
        raise ValueError("V18 protocol changed")
    if (output / "summary.json").is_file():
        raise FileExistsError("V18 output already finalized")
    v17_summary_path = root / config["source_v17_summary"]
    v17_bank_path = root / config["source_v17_bank"]
    state_path, dataset_path = root / config["source_state_bank"], root / config["source_dataset"]
    v17_summary = json.loads(v17_summary_path.read_text())
    if (v17_summary["status"] != "LRKZ_Q2_V17_IEEE_1024_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED" or
            v17_summary["source_hashes"]["response_bank"] != sha(v17_bank_path) or
            v17_summary["test_data_used"] or v17_summary["appendix_j_certified"]):
        raise ValueError("V17 prefix not verified")
    with np.load(v17_bank_path, allow_pickle=False) as prefix:
        prefix_scores, prefix_dirs, prefix_valid = prefix["scores"], prefix["directions"], prefix["valid"]
        centers, indices = prefix["centers"], prefix["center_indices"]
    with np.load(state_path, allow_pickle=False) as state:
        states, hutch = state["states"][:1024], state["hutchinson"][:1024]
        if not np.array_equal(centers, state["centers"][:1024]) or not np.array_equal(indices, state["center_indices"][:1024]):
            raise ValueError("V17 centers differ from frozen state bank")
    with np.load(dataset_path, allow_pickle=False) as data:
        train, q_scale, z_scale = data["train"].astype(int), data["q_scale"], data["z_scale"]
        retained = data["retained_output_indices"].astype(int)
        if not np.isin(indices, train).all() or not np.array_equal(centers, data["q"][indices]):
            raise ValueError("V18 centers are not train-only")
    rng = scientific_rng("sphere_direction", config["direction_namespace"])
    extension = rng.normal(size=(1024, 512, 99))
    extension /= np.linalg.norm(extension, axis=-1, keepdims=True)
    output.mkdir(parents=True, exist_ok=True)
    tasks = []
    for start in range(0, 1024, 8):
        stop = min(start + 8, 1024)
        tasks.append((start, centers[start:stop], states[start:stop], q_scale, z_scale,
                      retained, extension[start:stop], hutch[start:stop], config["scale"]))
    new_raw = np.full((1024, 512, 8), np.nan)
    new_valid = np.zeros((1024, 512), dtype=bool)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(chunk, task) for task in tasks]
        done = 0
        for future in as_completed(futures):
            start, raw, okay = future.result()
            new_raw[start:start + len(raw)], new_valid[start:start + len(raw)] = raw, okay
            done += len(raw)
            if done % 128 == 0:
                print(f"V18 {done}/1024 centers", flush=True)
    wall = time.perf_counter() - started
    if not new_valid.all() or not np.isfinite(new_raw).all():
        raise ValueError("V18 extension response bank incomplete")
    all_dirs = np.concatenate((prefix_dirs, extension), axis=1)
    all_scores = np.concatenate((prefix_scores, new_raw.mean(axis=-1)), axis=1)
    all_valid = np.concatenate((prefix_valid, new_valid), axis=1)
    bank_path = output / "response_bank.npz"
    np.savez_compressed(bank_path, scores=all_scores, directions=all_dirs, valid=all_valid,
                        centers=centers, center_indices=indices)
    rows = diagnostics(all_scores, all_dirs, all_valid, config["nested_direction_budgets"])
    report = {"status": "LRKZ_Q2_V18_IEEE_1536_DIRECTION_DIAGNOSTIC_NOT_CERTIFIED",
              "protocol_id": config["protocol_id"], "center_count": 1024,
              "direction_budgets": config["nested_direction_budgets"],
              "hutchinson_probes_per_center": 8, "wall_sec": wall,
              "new_response_calls": 1024 * 512, "test_data_used": False,
              "appendix_j_certified": False, "model_training_started": False,
              "rows": rows,
              "source_hashes": {"config": sha(config_path), "v17_summary": sha(v17_summary_path),
                                "v17_bank": sha(v17_bank_path), "state_bank": sha(state_path),
                                "dataset": sha(dataset_path), "response_bank": sha(bank_path),
                                "code": sha(Path(__file__))},
              "scope": "V17 prefix plus 512 prospectively fixed directions on the same 1024 train centers. Thresholds unchanged; no allocation S_pi, gate pass or model training is inferred."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
