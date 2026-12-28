"""Measure matched operator inference latency on validation inputs only."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_e06_same_backbone import (
    ROOT, SEEDS, SYSTEMS, VARIANTS, generic_projector, load_arrays,
    make_model, sha)
from rebuttal.run_e06_same_backbone_kuramoto import (
    arrays as kuramoto_arrays, model as kuramoto_model,
    random_projector as kuramoto_random_projector)


def run(device: str, output: Path, table: Path, *, batch_size: int = 256,
        warmups: int = 5, repeats: int = 25):
    if not torch.cuda.is_available() or not device.startswith("cuda:"):
        raise ValueError("explicit CUDA device required for matched timing")
    torch.cuda.set_device(torch.device(device))
    rows = []
    for system in ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem"):
        if system == "kuramoto64":
            arrays, _, _, _, projector = kuramoto_arrays()
        else:
            arrays, _, _, _, projector = load_arrays(system)
        val = arrays["val"].astype(int)[:batch_size]
        x = torch.as_tensor(((arrays["q"][val] - arrays["q_mean"])
                             / arrays["q_scale"]).astype(np.float32), device=device)
        for seed in SEEDS:
            for variant in ("original", *VARIANTS):
                if system == "kuramoto64":
                    chosen = (projector if variant != "generic" else
                              kuramoto_random_projector(projector, seed))
                    network = kuramoto_model(seed, chosen)
                    training = ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_KURAMOTO_V1"
                else:
                    chosen = (projector if variant != "generic" else
                              generic_projector(projector, system, seed))
                    network = make_model(system, seed, arrays, chosen)
                    training = ROOT / "rebuttal_runs/E06_GYPJ_SAME_BACKBONE_V1" / system
                checkpoint_hash = None
                if variant == "original":
                    network = network.backbone
                else:
                    checkpoint = training / variant / str(seed) / "checkpoint.pt"
                    network.load_state_dict(torch.load(checkpoint, map_location="cpu",
                                                       weights_only=False)["state_dict"])
                    checkpoint_hash = sha(checkpoint)
                network.float().to(device).eval()
                with torch.no_grad():
                    for _ in range(warmups):
                        network(x)
                    torch.cuda.synchronize(device)
                    samples = []
                    for _ in range(repeats):
                        started = time.perf_counter()
                        network(x)
                        torch.cuda.synchronize(device)
                        samples.append((time.perf_counter() - started) * 1000 / len(x))
                rows.append({"system": system, "seed": seed, "variant": variant,
                             "batch_size": len(x), "mean_ms_per_sample": statistics.mean(samples),
                             "sample_sd_ms_per_sample": statistics.stdev(samples),
                             "checkpoint_sha256": checkpoint_hash})
                del network
    table.parent.mkdir(parents=True, exist_ok=True)
    columns = ("system", "seed", "variant", "batch_size", "mean_ms_per_sample",
               "sample_sd_ms_per_sample", "checkpoint_sha256")
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    report = {"status": "PASS_SAME_BACKBONE_VALIDATION_INPUT_INFERENCE_TIMING",
              "device": device, "gpu_name": torch.cuda.get_device_name(device),
              "batch_size": batch_size, "warmups": warmups, "repeats": repeats,
              "rows": len(rows), "test_or_holdout_inputs_used": False,
              "per_seed_table_sha256": sha(table),
              "scope": "Forward-only FP32 latency on the original validation inputs. Excludes pretrained backbone construction, offline geometry and physical solver costs."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.device, args.out.resolve(), args.table.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "gpu_name", "batch_size", "rows")}, indent=2))


if __name__ == "__main__":
    main()
