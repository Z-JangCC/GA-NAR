"""Measure legacy checkpoint model-only inference latency on real inputs."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch


SETTINGS = (("ieee118_acpf", "relu"), ("kuramoto64", "relu"),
            ("nonlinear_heat_fem", "softplus"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.warmup < 1 or args.repeats < 2:
        raise ValueError("warmup >= 1 and repeats >= 2 are required")
    root = args.source_root.resolve()
    output = args.out.resolve()
    os.chdir(root)
    sys.path.insert(0, str(root))
    from ganar_lw_independent.data import load_independent_dataset
    from ganar_lw_independent.run_one import build_model

    torch.set_num_threads(1)
    rows = []
    for system, activation in SETTINGS:
        data = load_independent_dataset(system, root)
        x = torch.as_tensor(data.x[data.test], dtype=torch.float64)
        batches = list(x.split(256))
        for prefix, variant in (("pm", "legacy_baseline"), ("ganar", "legacy_ganar")):
            name = f"{prefix}_{activation}"
            folder = root / "ganar_lw_independent/results" / system / name / "0"
            model = build_model(name, data, anchor_features=False)
            if prefix == "ganar":
                model.anchor_only = True
            state = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=False)["state_dict"]
            model.load_state_dict(state, strict=True)
            model = model.double().eval()
            timings = []
            with torch.no_grad():
                for iteration in range(args.warmup + args.repeats):
                    start = time.perf_counter()
                    for batch in batches:
                        model(batch)
                    elapsed = time.perf_counter() - start
                    if iteration >= args.warmup:
                        timings.append(elapsed)
            rows.append({
                "protocol_id": "LEGACY_MAIN_RIDGE", "system": system,
                "activation": activation, "variant": variant, "seed": 0,
                "device": "cpu", "cpu_threads": 1, "dtype": "float64",
                "batch_size": 256, "n_samples": len(x), "warmup_rounds": args.warmup,
                "timed_rounds": args.repeats,
                "model_only_total_seconds_mean": statistics.mean(timings),
                "model_only_total_seconds_sample_sd": statistics.stdev(timings),
                "model_only_seconds_per_sample": statistics.mean(timings) / len(x),
                "total_parameters": sum(p.numel() for p in model.parameters()),
                "source_checkpoint": str(folder / "checkpoint.pt"),
                "input_contract": "standardized_x_only_no_solver_or_geometry_target",
                "status": "MEASURED_LEGACY_ONLY",
            })
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps([{k: row[k] for k in ("system", "variant", "model_only_seconds_per_sample")}
                      for row in rows], indent=2))


if __name__ == "__main__":
    main()
