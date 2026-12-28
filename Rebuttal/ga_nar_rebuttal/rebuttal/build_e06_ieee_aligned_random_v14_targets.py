"""Compute physical-response rho/pi targets for rank-matched random projectors."""
from __future__ import annotations
import argparse, json, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
from ganar.data.geometry import build_geometry_banks
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_e06_joint_operator import ROOT, sha, system_arrays
from rebuttal.run_e06_same_backbone import generic_projector

CONFIG = ROOT / "configs/gypj_e06_ieee_aligned_random_v14.json"
LOCK = ROOT / "configs/gypj_e06_ieee_aligned_random_locked_v14.json"
PARENT = ROOT / "configs/gypj_e06_ieee_lowlabel_centers_locked_v3.json"
SOURCE_CONFIG = ROOT / "configs/e04j_allocation_hutch_v3_1024centers.json"
PHYSICAL_BANK = ROOT / "rebuttal_runs/E04J_IEEE_ALLOCATION_HUTCH_V3_1024CENTERS/response_bank.npz"
STATE_BANK = ROOT / "rebuttal_runs/E04J_IEEE_RANK_HOLDOUT_V4/response_bank.npz"

def prepare(path):
    if path.exists():
        raise FileExistsError(path)
    config, source, parent = [json.loads(file.read_text()) for file in (CONFIG, SOURCE_CONFIG, PARENT)]
    if (config["status"] != "PRESPECIFIED_ALIGNED_RANDOM_GEOMETRY_CONTROL" or
            source["direction_namespace"] != "GYPJ_E04J_V3_ALLOCATION_LATENT_1024" or
            source["hutch_seed"] != 2026110803 or
            parent["status"] != "LOCKED_E06_IEEE_LOWLABEL_CENTERS_INCLUDED_V3" or
            config["holdout_used_for_selection"]):
        raise ValueError("aligned random protocol differs")
    raw, centers, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    with np.load(PHYSICAL_BANK, allow_pickle=False) as saved:
        original_centers = saved["centers"]
        original_hutch = saved["hutchinson"]
    if (centers.shape != original_centers.shape or
            not np.array_equal(centers, original_centers) or
            original_hutch.shape != (1024, 1024, 99)):
        raise ValueError("physical reference bank differs")
    report = {"status": "LOCKED_E06_IEEE_ALIGNED_RANDOM_V14_BEFORE_TARGETS",
              "config": config, "source_hashes": {
                  "config": sha(CONFIG), "source_config": sha(SOURCE_CONFIG),
                  "parent": sha(PARENT), "dataset": sha(dataset),
                  "geometry": sha(geometry), "state_bank": sha(STATE_BANK),
                  "physical_bank": sha(PHYSICAL_BANK), "builder": sha(Path(__file__)),
                  "response_code": sha(ROOT / "rebuttal/response_v2.py")},
              "physical_projector_rank": int(round(float(np.trace(projector)))),
              "holdout_used_for_selection": False}
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report

def compute_chunk(task):
    start, centers, states, directions, hutch, q_scale, z_scale, retained, scale = task
    physical = make_system("ieee118_acpf")
    result = np.empty((len(centers), 8, hutch.shape[1]), dtype=np.float64)
    for i, (q, state) in enumerate(zip(centers, states)):
        for j, direction in enumerate(directions[i]):
            scores, okay = response_scores_v2(physical, state, q, q_scale, z_scale,
                                               retained, direction, scale, hutch[i])
            if not okay:
                raise ValueError(f"invalid random-projector response center {start+i} dir {j}")
            result[i, j] = scores
    return start, result

def build(lock_path, output):
    if output.exists():
        raise FileExistsError(output)
    lock = json.loads(lock_path.read_text())
    config = lock["config"]
    paths = {"config": CONFIG, "source_config": SOURCE_CONFIG, "parent": PARENT,
             "state_bank": STATE_BANK, "physical_bank": PHYSICAL_BANK,
             "builder": Path(__file__), "response_code": ROOT / "rebuttal/response_v2.py"}
    if (lock["status"] != "LOCKED_E06_IEEE_ALIGNED_RANDOM_V14_BEFORE_TARGETS" or
            any(lock["source_hashes"][key] != sha(file) for key, file in paths.items())):
        raise ValueError("random target source changed")
    source = json.loads(SOURCE_CONFIG.read_text())
    raw, centers, _, _, projector, dataset, geometry, _ = system_arrays("ieee118_acpf")
    if lock["source_hashes"]["dataset"] != sha(dataset) or lock["source_hashes"]["geometry"] != sha(geometry):
        raise ValueError("training data or geometry changed")
    with np.load(STATE_BANK, allow_pickle=False) as saved:
        states = saved["states"][:1024]
        source_centers = saved["centers"][:1024]
    with np.load(PHYSICAL_BANK, allow_pickle=False) as saved:
        hutch = saved["hutchinson"]
        center_indices = saved["center_indices"].astype(int)
    if not np.array_equal(centers, source_centers) or len(states) != 1024:
        raise ValueError("geometry center alignment differs")
    geometry = build_geometry_banks(1024, 99, namespace=source["direction_namespace"])
    output.mkdir(parents=True)
    rows = []
    for seed in config["seeds"]:
        random_p = generic_projector(projector, "ieee118_acpf", seed)
        complement = np.eye(99) - random_p
        directions = np.concatenate((geometry.dominant_latent[:, :4] @ random_p.T,
                                     geometry.complement_latent[:, :4] @ complement.T), axis=1)
        directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
        tasks = []
        for start in range(0, 1024, config["chunk_size"]):
            stop = min(start + config["chunk_size"], 1024)
            tasks.append((start, centers[start:stop], states[start:stop],
                          directions[start:stop], hutch[start:stop], raw["q_scale"],
                          raw["z_scale"], raw["retained_output_indices"].astype(int),
                          config["scale"]))
        started = time.perf_counter()
        values = np.empty((1024, 8, 1024), dtype=np.float64)
        with ProcessPoolExecutor(max_workers=config["workers"]) as pool:
            futures = [pool.submit(compute_chunk, task) for task in tasks]
            for future in as_completed(futures):
                start, chunk = future.result()
                values[start:start + len(chunk)] = chunk
        if not np.isfinite(values).all():
            raise ValueError("nonfinite random geometry response")
        dominant = values[:, :4].mean(axis=(1, 2))
        complement_energy = values[:, 4:].mean(axis=(1, 2))
        total = dominant + complement_energy
        normalizer = float(total.mean())
        rho = total / (total + normalizer)
        pi = np.stack((dominant / total, complement_energy / total), axis=1)
        folder = output / str(seed)
        folder.mkdir()
        target_file = folder / "targets.npz"
        np.savez_compressed(target_file, centers=centers, center_indices=center_indices,
                            rho=rho, pi=pi, projector=random_p,
                            rho_normalizer=normalizer)
        rows.append({"seed": seed, "targets_sha256": sha(target_file),
                     "wall_sec": time.perf_counter() - started,
                     "physical_response_calls": 8192,
                     "nominal_rhs_actions": 16777216,
                     "rho_sample_sd": float(np.std(rho, ddof=1)),
                     "pi_dominant_sample_sd": float(np.std(pi[:, 0], ddof=1))})
    report = {"status": "E06_IEEE_ALIGNED_RANDOM_TARGETS_READY_UNEVALUATED",
              "rows": rows, "source_hashes": {"lock": sha(lock_path),
                                                "physical_bank": sha(PHYSICAL_BANK),
                                                "code": sha(Path(__file__))},
              "holdout_used_for_selection": False}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--lock", type=Path, default=LOCK)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = prepare(args.lock.resolve()) if args.prepare else build(args.lock.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "rows": result.get("rows")}, indent=2))

if __name__ == "__main__":
    main()
