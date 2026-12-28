"""Replay V20 nested direction budgets from saved physical responses."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ganar.protocol.rng import scientific_rng
from ganar.systems import make_system
from rebuttal.response_v2 import response_scores_v2
from rebuttal.run_abok_v20_ieee_direction_extension import measure


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(root: Path, config_path: Path, runs: Path, output: Path) -> dict:
    root, config_path, runs, output = (path.resolve() for path in
                                           (root, config_path, runs, output))
    config = json.loads(config_path.read_text())
    summary_path = runs / "summary.json"
    summary = json.loads(summary_path.read_text())
    v19_path = root / config["source_v19_global_bank"]
    extension_path = runs / "extension_bank.npz"
    dataset_path = root / config["source_dataset"]
    if (summary["status"] != "V20_DIRECTION_BUDGET_SENSITIVITY_COMPLETE_NOT_GATE" or
            summary["source_sha256"]["config"] != sha(config_path) or
            summary["source_sha256"]["v19_global_bank"] != sha(v19_path) or
            summary["source_sha256"]["extension_bank"] != sha(extension_path) or
            summary["source_sha256"]["dataset"] != sha(dataset_path) or
            summary["test_used"] or summary["gate_certification"]):
        raise ValueError("V20 source contract differs")
    with np.load(v19_path, allow_pickle=False) as base:
        indices, centers, states = (base[name] for name in
                                    ("center_indices", "centers", "states"))
        directions, hutch, base_raw = (base[name] for name in
                                        ("directions", "hutchinson", "raw_scores"))
    with np.load(extension_path, allow_pickle=False) as extension:
        indices_extra = extension["center_indices"]
        extra_directions = extension["directions"]
        extra_raw, valid = extension["raw_scores"], extension["valid"]
    with np.load(dataset_path, allow_pickle=False) as dataset:
        train, val, test = (dataset[name].astype(int) for name in
                             ("train", "val", "test"))
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        retained = dataset["retained_output_indices"].astype(int)
    expected = scientific_rng("sphere_direction", config["new_direction_namespace"]).normal(
        size=extra_directions.shape)
    expected /= np.linalg.norm(expected, axis=-1, keepdims=True)
    if (not np.array_equal(indices, indices_extra) or
            not np.isin(indices, train).all() or
            np.intersect1d(indices, val).size or np.intersect1d(indices, test).size or
            extra_directions.shape != (1024, 768, 99) or
            extra_raw.shape != (1024, 768, 8) or
            not np.array_equal(extra_directions, expected) or
            not valid.all() or not np.isfinite(extra_raw).all()):
        raise ValueError("V20 center, RNG or response-bank contract failed")
    with threadpool_limits(limits=1):
        score, ok = response_scores_v2(
            make_system("ieee118_acpf"), states[0], centers[0],
            q_scale, z_scale, retained, extra_directions[0, 0],
            config["scale"], hutch[0])
    spot_error = float(np.max(np.abs(score - extra_raw[0, 0]))) if ok else float("inf")
    if spot_error > 1e-10:
        raise ValueError("V20 physical spot response differs")
    all_directions = np.concatenate((directions, extra_directions), axis=1)
    all_scores = np.concatenate((base_raw, extra_raw), axis=1).mean(axis=-1)
    rows = [measure(all_scores, all_directions, budget, config["rank_mass_rule"])
            for budget in config["nested_direction_budgets"]]
    for actual, saved in zip(rows, summary["rows"], strict=True):
        for key in ("directions_per_center", "rank", "Q_sub_pass", "E_proj_pass"):
            if actual[key] != saved[key]:
                raise ValueError(f"V20 nested {key} differs")
        for key in ("Q_sub", "E_proj"):
            if not np.isclose(actual[key], saved[key], rtol=0, atol=1e-10):
                raise ValueError(f"V20 nested {key} differs")
    report = {"status": "PASS_V20_DIRECTION_BUDGET_PHYSICAL_REPLAY_NOT_GATE",
              "rows": rows, "physical_spot_max_abs_error": spot_error,
              "center_count": len(indices), "test_used": False,
              "gate_certification": False,
              "source_sha256": {"config": sha(config_path),
                                "summary": sha(summary_path),
                                "v19_global_bank": sha(v19_path),
                                "extension_bank": sha(extension_path),
                                "code": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.root, args.config, args.runs, args.out)
    print(json.dumps({"status": report["status"], "rows": report["rows"]}, indent=2))


if __name__ == "__main__":
    main()
