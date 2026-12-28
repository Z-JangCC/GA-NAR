"""Resume interrupted random-projector target construction without replacing seed 0."""
from __future__ import annotations
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from ganar.data.geometry import build_geometry_banks
from rebuttal.build_e06_ieee_aligned_random_v14_targets import (
    CONFIG, LOCK, PHYSICAL_BANK, SOURCE_CONFIG, STATE_BANK, compute_chunk)
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_e06_same_backbone import generic_projector

OUTPUT = ROOT / "rebuttal_runs/E06_GYPJ_IEEE_ALIGNED_RANDOM_TARGETS_V14"
SPOT_CENTERS = (0, 511, 1023)

def inputs(seed):
    lock = json.loads(LOCK.read_text())
    source = json.loads(SOURCE_CONFIG.read_text())
    config = json.loads(CONFIG.read_text())
    if (lock["status"] != "LOCKED_E06_IEEE_ALIGNED_RANDOM_V14_BEFORE_TARGETS" or
            lock["source_hashes"]["config"] != sha(CONFIG) or
            lock["source_hashes"]["physical_bank"] != sha(PHYSICAL_BANK) or
            lock["source_hashes"]["state_bank"] != sha(STATE_BANK) or
            seed not in config["seeds"]):
        raise ValueError("aligned random source changed")
    raw, centers, _, _, projector, _, _, _ = system_arrays("ieee118_acpf")
    with np.load(STATE_BANK, allow_pickle=False) as saved:
        states = saved["states"][:1024]
        source_centers = saved["centers"][:1024]
    with np.load(PHYSICAL_BANK, allow_pickle=False) as saved:
        hutch = saved["hutchinson"]
        center_indices = saved["center_indices"]
    if not np.array_equal(centers, source_centers):
        raise ValueError("source center mismatch")
    random_projector = generic_projector(projector, "ieee118_acpf", seed)
    latent = build_geometry_banks(1024, 99, namespace=source["direction_namespace"])
    directions = np.concatenate((latent.dominant_latent[:, :4] @ random_projector.T,
                                 latent.complement_latent[:, :4] @ (np.eye(99) - random_projector).T), axis=1)
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    return raw, centers, states, hutch, center_indices, random_projector, directions, config

def verify_spots(seed):
    raw, centers, states, hutch, center_indices, projector, directions, config = inputs(seed)
    file = OUTPUT / str(seed) / "targets.npz"
    with np.load(file, allow_pickle=False) as saved:
        target_centers, target_ids = saved["centers"], saved["center_indices"]
        rho, pi, target_projector = saved["rho"], saved["pi"], saved["projector"]
        normalizer = float(saved["rho_normalizer"])
    if (not np.array_equal(target_centers, centers) or
            not np.array_equal(target_ids, center_indices) or
            not np.allclose(projector, target_projector, atol=1e-10) or
            rho.shape != (1024,) or pi.shape != (1024, 2) or
            not np.isfinite(rho).all() or not np.isfinite(pi).all() or
            np.max(np.abs(pi.sum(axis=1) - 1)) > 1e-10):
        raise ValueError(f"random targets invalid: seed {seed}")
    errors = []
    for index in SPOT_CENTERS:
        _, values = compute_chunk((index, centers[index:index+1], states[index:index+1],
                                   directions[index:index+1], hutch[index:index+1],
                                   raw["q_scale"], raw["z_scale"],
                                   raw["retained_output_indices"].astype(int),
                                   config["scale"]))
        dominant = float(values[0, :4].mean())
        complement = float(values[0, 4:].mean())
        total = dominant + complement
        expected_rho = total / (total + normalizer)
        expected_pi = np.array((dominant / total, complement / total))
        errors.append(max(abs(expected_rho - rho[index]),
                          float(np.max(np.abs(expected_pi - pi[index])))))
    if max(errors) > 1e-10:
        raise ValueError(f"random response spot replay failed: seed {seed}")
    return {"seed": seed, "targets_sha256": sha(file),
            "physical_response_calls": 8192, "nominal_rhs_actions": 16777216,
            "rho_sample_sd": float(np.std(rho, ddof=1)),
            "pi_dominant_sample_sd": float(np.std(pi[:, 0], ddof=1)),
            "max_response_spot_abs_error": max(errors)}

def resume(seed, workers):
    raw, centers, states, hutch, center_indices, projector, directions, config = inputs(seed)
    folder = OUTPUT / str(seed)
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True)
    values = np.empty((1024, 8, 1024), dtype=np.float64)
    tasks = []
    for start in range(0, 1024, config["chunk_size"]):
        stop = min(start + config["chunk_size"], 1024)
        tasks.append((start, centers[start:stop], states[start:stop],
                      directions[start:stop], hutch[start:stop], raw["q_scale"],
                      raw["z_scale"], raw["retained_output_indices"].astype(int),
                      config["scale"]))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for future in as_completed(pool.submit(compute_chunk, task) for task in tasks):
            start, chunk = future.result()
            values[start:start + len(chunk)] = chunk
            print(f"seed {seed} centers {start}:{start+len(chunk)} complete", flush=True)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite random response values")
    dominant = values[:, :4].mean(axis=(1, 2))
    complement = values[:, 4:].mean(axis=(1, 2))
    total = dominant + complement
    normalizer = float(total.mean())
    rho = total / (total + normalizer)
    pi = np.stack((dominant / total, complement / total), axis=1)
    file = folder / "targets.npz"
    np.savez_compressed(file, centers=centers, center_indices=center_indices,
                        rho=rho, pi=pi, projector=projector,
                        rho_normalizer=normalizer)
    report = verify_spots(seed)
    report.update({"wall_sec": time.perf_counter() - started,
                   "execution_workers": workers, "resumed": True})
    (folder / "target_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

def finalize():
    if (OUTPUT / "summary.json").exists():
        raise FileExistsError(OUTPUT / "summary.json")
    rows = [verify_spots(seed) for seed in (0, 1, 2)]
    for row in rows:
        metadata = OUTPUT / str(row["seed"]) / "target_audit.json"
        if metadata.exists():
            saved = json.loads(metadata.read_text())
            row["wall_sec"] = saved["wall_sec"]
            row["execution_workers"] = saved["execution_workers"]
            row["resumed"] = True
        else:
            row["wall_sec"] = None
            row["execution_workers"] = 16
            row["resumed"] = False
    report = {"status": "E06_IEEE_ALIGNED_RANDOM_TARGETS_READY_UNEVALUATED",
              "rows": rows, "source_hashes": {"lock": sha(LOCK),
                                                 "physical_bank": sha(PHYSICAL_BANK),
                                                 "original_builder": json.loads(LOCK.read_text())["source_hashes"]["builder"],
                                                 "resume_code": sha(Path(__file__))},
              "execution_note": "Original 16-worker process exited 143 after seed 0 was saved. Seed 0 was kept; missing seeds use the identical response function with fewer workers. Three fixed-center direct replays per seed validate target formulas. Seed 0 wall time was not recorded and is null.",
              "holdout_used_for_selection": False}
    (OUTPUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=(1, 2))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.finalize:
        report = finalize()
        print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))
    else:
        if args.seed is None:
            parser.error("--seed required")
        report = resume(args.seed, args.workers)
        print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
