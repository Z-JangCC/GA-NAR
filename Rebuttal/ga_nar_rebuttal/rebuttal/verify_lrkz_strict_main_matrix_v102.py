"""Replay archived Table 3 vectors and spot-check all 108 strict checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch


SYSTEMS = ("ieee118_acpf", "kuramoto64", "nonlinear_heat_fem")
ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")
VARIANTS = ("legacy_baseline", "legacy_ganar")
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def verify(release: Path, root: Path, output: Path) -> dict:
    sys.path.insert(0, str(release))
    from ganar_lw_independent.data import load_independent_dataset
    from ganar_lw_independent.run_one import build_model

    source_path = root / "rebuttal_runs/E01/replayed_main_table.csv"
    with source_path.open(newline="") as stream:
        source_rows = list(csv.DictReader(stream))
    if len(source_rows) != 108:
        raise ValueError("strict Table 3 checkpoint matrix is not 108 rows")
    lookup = {(row["system"], row["activation"], row["variant"],
               int(row["seed"])): row for row in source_rows}
    if len(lookup) != 108:
        raise ValueError("strict Table 3 checkpoint matrix has duplicate cells")
    torch.set_num_threads(4)
    systems, cells = {}, []
    for system in SYSTEMS:
        data = load_independent_dataset(system, release)
        with np.load(release / "data_store/processed" / system / "dataset.npz") as raw:
            target = ((raw["z"][data.test] - raw["z_mean"]) /
                      raw["z_scale"])
        x = torch.as_tensor(data.x[data.test], dtype=torch.float64)
        systems[system] = {"dataset_sha256": data.manifest["dataset_sha256"],
                           "test_count": len(data.test)}
        for activation in ACTIVATIONS:
            by_variant = {}
            for variant in VARIANTS:
                name = ("pm_" if variant == "legacy_baseline" else "ganar_") + activation
                part = []
                for seed in SEEDS:
                    row = lookup[(system, activation, variant, seed)]
                    folder = (root / "rebuttal_runs/E01" / system / activation /
                              variant / str(seed))
                    vector_path = folder / "predictions_test.npz"
                    metric_path = folder / "metrics.json"
                    manifest_path = folder / "artifact_manifest.json"
                    metric = json.loads(metric_path.read_text())
                    manifest = json.loads(manifest_path.read_text())
                    checkpoint_path = (release / "ganar_lw_independent/results" /
                                       system / name / str(seed) / "checkpoint.pt")
                    with np.load(vector_path, allow_pickle=False) as vectors:
                        prediction = vectors["prediction_std"]
                        residual = vectors["residual_raw"]
                        test_index = vectors["test_index"]
                    if (row["experiment_id"] != "E01" or
                            row["protocol_id"] != "LEGACY_MAIN_RIDGE" or
                            row["status"] != "REPLAYED_MSE_AND_RESIDUAL" or
                            row["checkpoint_sha256"] != sha(checkpoint_path) or
                            row["dataset_sha256"] != data.manifest["dataset_sha256"] or
                            row["prediction_sha256"] != array_sha(prediction) or
                            row["residual_sha256"] != array_sha(residual) or
                            manifest["vectors_sha256"] != sha(vector_path) or
                            manifest["checkpoint_sha256"] != sha(checkpoint_path) or
                            manifest["dataset_sha256"] != data.manifest["dataset_sha256"] or
                            metric["checkpoint_sha256"] != sha(checkpoint_path) or
                            not np.array_equal(test_index, data.test) or
                            prediction.shape != target.shape or
                            residual.shape[0] != len(target)):
                        raise ValueError(f"strict vector/checkpoint provenance mismatch: {folder}")
                    mse = float(np.mean((prediction - target) ** 2))
                    norms = (np.linalg.norm(residual, axis=1) /
                             math.sqrt(residual.shape[1]))
                    residual_mean = float(norms.mean())
                    if (not math.isclose(mse, float(row["replayed_mse_std"]),
                                         rel_tol=1e-12, abs_tol=1e-15) or
                            not math.isclose(residual_mean,
                                             float(row["replayed_residual_norm_mean"]),
                                             rel_tol=1e-12, abs_tol=1e-15)):
                        raise ValueError(f"strict MSE/residual vector replay mismatch: {folder}")
                    model = build_model(name, data, anchor_features=False)
                    if variant == "legacy_ganar":
                        model.anchor_only = True
                    state = torch.load(checkpoint_path, map_location="cpu",
                                       weights_only=True)["state_dict"]
                    model.load_state_dict(state, strict=True)
                    model = model.double().eval()
                    spots = np.asarray([0, len(target) // 2, len(target) - 1])
                    with torch.no_grad():
                        replayed = model(x[spots]).cpu().numpy()
                    if not np.allclose(replayed, prediction[spots],
                                       rtol=1e-10, atol=1e-12):
                        raise ValueError(f"strict checkpoint prediction differs: {folder}")
                    part.append({"seed": seed, "mse": mse,
                                 "residual_mean": residual_mean,
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "vectors_sha256": sha(vector_path)})
                by_variant[variant] = part
            baseline, full = by_variant["legacy_baseline"], by_variant["legacy_ganar"]
            cells.append({"system": system, "activation": activation,
                          "baseline_mse_mean": float(np.mean([row["mse"] for row in baseline])),
                          "full_mse_mean": float(np.mean([row["mse"] for row in full])),
                          "baseline_residual_mean": float(np.mean(
                              [row["residual_mean"] for row in baseline])),
                          "full_residual_mean": float(np.mean(
                              [row["residual_mean"] for row in full])),
                          "mse_seed_wins": sum(full[i]["mse"] < baseline[i]["mse"]
                                               for i in SEEDS),
                          "residual_seed_wins": sum(
                              full[i]["residual_mean"] < baseline[i]["residual_mean"]
                              for i in SEEDS),
                          "paired_seeds": by_variant})
    mse_wins = sum(row["full_mse_mean"] < row["baseline_mse_mean"] for row in cells)
    residual_wins = sum(row["full_residual_mean"] < row["baseline_residual_mean"]
                        for row in cells)
    seed_residual_wins = sum(row["residual_seed_wins"] for row in cells)
    if (len(cells) != 18 or mse_wins != 18 or residual_wins != 17 or
            seed_residual_wins != 49 or
            sum(row["mse_seed_wins"] for row in cells) != 54):
        raise ValueError("strict Table 3 aggregate differs from reported values")
    result = {"status": "PASS_LRKZ_V102_108_STRICT_CHECKPOINT_SPOT_AND_VECTOR_REPLAY",
              "models": 108, "settings": 18, "seeds_per_setting": 3,
              "checkpoint_prediction_spots": 3,
              "mse_mean_wins": mse_wins,
              "mse_seed_wins": 54,
              "residual_mean_wins": residual_wins,
              "residual_seed_wins": seed_residual_wins,
              "systems": systems, "cells": cells,
              "source_hashes": {"strict_e01_table": sha(source_path),
                                "strict_replay_code": sha(root / "rebuttal/replay_main_table.py"),
                                "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("release", "root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.release.resolve(), args.root.resolve(),
                    args.out.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "models", "settings", "mse_mean_wins",
                       "residual_mean_wins", "residual_seed_wins")}, indent=2))


if __name__ == "__main__":
    main()
