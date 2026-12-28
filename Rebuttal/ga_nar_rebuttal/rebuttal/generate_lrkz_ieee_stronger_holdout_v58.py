"""Generate a fresh IEEE real-solver holdout after V57 model freeze."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ganar.data.dataset import _generate_chunk
from ganar.systems import make_system


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""): h.update(b)
    return h.hexdigest()


def generate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_STRONGER_ACTIVE_REAL_SOLVER_HOLDOUT_V58" or
            config["status"] != "LOCKED_BEFORE_V57_MODEL_COMPLETION_AND_V58_LABELS" or
            config["count"] != 1000 or config["sampler_seed"] != 2026115891 or
            not config["models_frozen_before_holdout_generation"] or
            not config["heldout_outcomes_not_used_for_selection"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V58 protocol changed")
    if output.exists() and any(output.iterdir()): raise FileExistsError(output)
    training = root / config["training_protocol"]
    launch_path = root / config["model_source"] / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if launch["passed_processes"] != 54 or launch["failed_processes"] != 0 or launch["test_used_for_selection"]:
        raise ValueError("V57 models are not frozen")
    physics = make_system("ieee118_acpf")
    rng = np.random.default_rng(config["sampler_seed"])
    scale = rng.uniform(.85, 1.15, (1000, 1))
    eps = rng.uniform(-.05, .05, (1000, physics.parameter_dimension))
    q = scale * (1 + eps)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=config["solver_workers"]) as pool:
        z = np.concatenate(list(pool.map(_generate_chunk,
            [("ieee118_acpf", part) for part in np.array_split(q, 8)])))
    residual = np.asarray([np.linalg.norm(physics.residual(s, p))/math.sqrt(physics.state_dimension)
                           for s, p in zip(z, q)])
    if residual.max() > config["physical_residual_max"] or not np.isfinite(z).all():
        raise ValueError("V58 physical labels invalid")
    dataset = root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
    with np.load(dataset, allow_pickle=False) as source:
        old = {row.tobytes() for row in np.ascontiguousarray(source["q"])}
    rows = [row.tobytes() for row in np.ascontiguousarray(q)]
    if len(set(rows)) != len(rows) or any(row in old for row in rows): raise ValueError("V58 overlap original")
    prior = {"V22": root/"rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V22/ieee118_acpf/labels.npz",
             "V24": root/"rebuttal_runs/LRKZ_H7_INDEPENDENT_HOLDOUT_V24/ieee118_acpf/labels.npz",
             "V31": root/"rebuttal_runs/LRKZ_H7_SHUFFLED_HOLDOUT_V31/ieee118_acpf/labels.npz",
             "V33": root/"rebuttal_runs/LRKZ_FULL18_HOLDOUT_V33/ieee118_acpf/labels.npz",
             "V35": root/"rebuttal_runs/LRKZ_IEEE_REVISED_HOLDOUT_V35/labels.npz",
             "V37": root/"rebuttal_runs/LRKZ_IEEE_MODULATION_HOLDOUT_V37/labels.npz"}
    overlaps = {}
    for name, path in prior.items():
        with np.load(path, allow_pickle=False) as old_data:
            old_rows = {row.tobytes() for row in np.ascontiguousarray(old_data["q"])}
        overlap = sum(row in old_rows for row in rows)
        if overlap: raise ValueError(f"V58 overlap {name}")
        overlaps[name] = {"count": overlap, "source_sha256": sha(path)}
    output.mkdir(parents=True)
    labels = output/"labels.npz"
    np.savez_compressed(labels, q=q, z=z, physical_residuals=residual)
    result = {"status":"LRKZ_V58_NEW_IEEE_REAL_SOLVER_LABELS_UNEVALUATED","count":1000,
              "system":"ieee118_acpf","sampler_seed":config["sampler_seed"],
              "input_overlap_original":0,"prior_holdout_overlaps":overlaps,
              "max_physical_label_residual":float(residual.max()),
              "generation_wall_sec":time.perf_counter()-started,
              "models_frozen_before_holdout_generation":True,"model_evaluation_started":False,
              "revised_source_numeric_gate_pass":True,"original_appendix_j_certified":False,
              "source_hashes":{"config":sha(config_path),"training_config":sha(training),
                               "training_launch":sha(launch_path),"dataset":sha(dataset),
                               "labels":sha(labels),"generator_code":sha(Path(__file__))}}
    (output/"summary.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    p=argparse.ArgumentParser(); p.add_argument("--root",type=Path,required=True); p.add_argument("--config",type=Path,required=True); p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(); r=generate(a.root.resolve(),a.config.resolve(),a.out.resolve()); print(json.dumps({"status":r["status"],"count":r["count"]},indent=2))

if __name__ == "__main__": main()
