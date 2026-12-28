"""Time representative continuation/JVP calls and center setup for Q3."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np

from ganar.data import load_dataset
from ganar.data.geometry import build_geometry_banks
from ganar.nrgd.build_geometry import _ordered_centers
from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system
from rebuttal.build_ieee_geometry_v2 import center_indices as ieee_center_indices
from rebuttal.response_v2 import response_scores_v2


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure_system(workspace: Path, root: Path, system: str) -> dict:
    original_path = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE/data_store/processed" / system / "dataset.npz"
    geometry_path = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
                     if system == "ieee118_acpf" else original_path)
    with np.load(original_path, allow_pickle=False) as original:
        full_states = original["z"]
    with np.load(geometry_path, allow_pickle=False) as ds:
        q, z, train = ds["q"], ds["z"], ds["train"].astype(int)
        q_scale, z_scale = ds["q_scale"], ds["z_scale"]
        retained = ds["retained_output_indices"].astype(int) if system == "ieee118_acpf" else None
    center_count = 1024 if system == "ieee118_acpf" else 512
    started = time.perf_counter()
    if system == "ieee118_acpf":
        indices = ieee_center_indices(train, center_count)
    else:
        bundle = load_dataset(system)
        indices = _ordered_centers(bundle, center_count)
    centers = q[indices]
    states = full_states[indices] if system == "ieee118_acpf" else z[indices]
    banks = build_geometry_banks(center_count, q.shape[1], namespace=system)
    center_setup_sec = time.perf_counter() - started
    if len(centers) != center_count or len(states) != center_count:
        raise ValueError("Center setup incomplete")
    import ganar.nrgd.finite_scale as finite_scale
    import rebuttal.response_v2 as response_v2
    module = response_v2 if system == "ieee118_acpf" else finite_scale
    original_continuation = module.continue_from_center
    original_jvp = module.solution_sensitivity_jvps
    continuation_times, jvp_times, response_times = [], [], []

    def timed_continuation(*args, **kwargs):
        started = time.perf_counter()
        result = original_continuation(*args, **kwargs)
        continuation_times.append(time.perf_counter() - started)
        return result

    def timed_jvp(*args, **kwargs):
        started = time.perf_counter()
        result = original_jvp(*args, **kwargs)
        jvp_times.append(time.perf_counter() - started)
        return result

    module.continue_from_center = timed_continuation
    module.solution_sensitivity_jvps = timed_jvp
    try:
        physics = make_system(system)
        for i in range(4):
            for direction_index in range(8):
                started = time.perf_counter()
                args = (physics, states[i], centers[i], q_scale, z_scale)
                tail = (banks.directions[i, direction_index], .02, banks.hutchinson[i])
                if system == "ieee118_acpf":
                    values, valid = response_scores_v2(*(args + (retained,) + tail))
                else:
                    values, valid = estimate_standardized_response_scores(*(args + tail))
                response_times.append(time.perf_counter() - started)
                if not valid or not np.isfinite(values).all():
                    raise ValueError(f"Sampled physical response failed: {system}/{i}/{direction_index}")
    finally:
        module.continue_from_center = original_continuation
        module.solution_sensitivity_jvps = original_jvp
    if len(continuation_times) != 64 or len(jvp_times) != 64 or len(response_times) != 32:
        raise ValueError("Sampled component-call counts differ")
    return {"system": system, "centers": center_count,
            "center_selection_and_direction_bank_sec": center_setup_sec,
            "sampled_responses": 32,
            "sampled_continuations": len(continuation_times),
            "sampled_jvp_factorizations": len(jvp_times),
            "response_mean_sec": statistics.mean(response_times),
            "response_sample_sd_sec": statistics.stdev(response_times),
            "continuation_mean_sec_per_endpoint": statistics.mean(continuation_times),
            "continuation_sample_sd_sec_per_endpoint": statistics.stdev(continuation_times),
            "jvp_mean_sec_per_endpoint": statistics.mean(jvp_times),
            "jvp_sample_sd_sec_per_endpoint": statistics.stdev(jvp_times),
            "sampled_response_total_wall_sec": sum(response_times),
            "sampled_continuation_total_sec": sum(continuation_times),
            "sampled_jvp_total_sec": sum(jvp_times),
            "source_sha256": {"dataset": sha(geometry_path),
                              "original_dataset": sha(original_path)}}


def run(workspace: Path, root: Path, output: Path) -> dict:
    workspace, root, output = (path.resolve() for path in (workspace, root, output))
    rows = [measure_system(workspace, root, system) for system in
            ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")]
    report = {"status": "PASS_Q3_ORIGINAL_BUDGET_COMPONENT_SAMPLE_TIMING",
              "rows": rows, "sampled_response_scale": .02,
              "sampled_centers_per_system": 4,
              "response_directions_per_center": 8,
              "source_sha256": {"code": sha(Path(__file__))},
              "scope": "Independent serial microtiming on 32 original-protocol physical responses per system. Center selection plus random-bank preparation is timed once. Continuation and JVP timings are nested inside each sampled response and are not full parallel geometry wall times; full pipeline wall and operation counts are reported separately."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.workspace, args.root, args.out)
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
