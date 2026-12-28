"""Pair every legacy center-bank run with its immutable seed-matched baseline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


ACTIVATIONS = {"ieee118_acpf": "relu", "kuramoto64": "relu",
               "nonlinear_heat_fem": "softplus"}
BANKS = (101, 202, 303)
SEEDS = (0, 1, 2)


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit(root: Path, output: Path, table: Path) -> dict:
    root, output, table = root.resolve(), output.resolve(), table.resolve()
    legacy_path = root / "audits/abok_e04r_legacy_path_verification.json"
    legacy = json.loads(legacy_path.read_text())
    if (legacy["status"] != "PASS_27_LEGACY_PATH_CHECKPOINT_REPLAY_NOT_PAPER_FAITHFUL" or
            legacy["jobs"] != 27 or legacy["paper_faithful_result"] or
            legacy["test_used_for_selection"]):
        raise ValueError("legacy center-bank run audit is incomplete")
    indexed = {(r["system"], int(r["bank_seed"]), int(r["train_seed"])): r
               for r in legacy["rows"]}
    expected = {(s, b, t) for s in ACTIVATIONS for b in BANKS for t in SEEDS}
    if set(indexed) != expected or len(legacy["rows"]) != len(expected):
        raise ValueError("legacy center-bank factorial has missing or repeated rows")
    source_hashes = {"legacy_verification": sha(legacy_path)}
    bank_budget = []
    rows = []
    for system, activation in ACTIVATIONS.items():
        dataset_path = (root.parent.parent / "GA_NAR_LW_LATEST_REPRO_RELEASE" /
                        "data_store/processed" / system / "dataset.npz")
        dataset_sha = sha(dataset_path)
        with np.load(dataset_path, allow_pickle=False) as dataset:
            q_original = dataset["q"]
            z_original = dataset["z"]
            q_mean_original = dataset["q_mean"]
            q_scale_original = dataset["q_scale"]
            train = set(dataset["train"].astype(int).tolist())
            val = set(dataset["val"].astype(int).tolist())
            test = set(dataset["test"].astype(int).tolist())
        if train & val or train & test or val & test:
            raise ValueError(f"supervised split overlaps: {system}")
        source_hashes[f"dataset/{system}"] = dataset_sha
        geometry_dataset_path = (root / "data_store/processed/ieee118_acpf_v2/dataset.npz"
                                 if system == "ieee118_acpf" else dataset_path)
        geometry_dataset_sha = sha(geometry_dataset_path)
        with np.load(geometry_dataset_path, allow_pickle=False) as geometry_data:
            if (not np.array_equal(geometry_data["q"], q_original) or
                    not np.array_equal(geometry_data["q_mean"], q_mean_original) or
                    not np.array_equal(geometry_data["q_scale"], q_scale_original) or
                    any(set(geometry_data[name].astype(int).tolist()) != indices
                        for name, indices in (("train", train), ("val", val), ("test", test)))):
                raise ValueError(f"geometry and model supervised inputs differ: {system}")
        source_hashes[f"geometry_dataset/{system}"] = geometry_dataset_sha
        for bank in BANKS:
            bank_dir = (root / "rebuttal_runs/E04_R_EXPLORATORY_BANK_PREP" /
                        system / str(bank))
            bank_path = bank_dir / "response_bank.npz"
            manifest_path = bank_dir / "response_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            with np.load(bank_path, allow_pickle=False) as saved:
                indices = saved["center_indices"].astype(int)
                directions = saved["directions"]
                scores = saved["scores"]
                hutchinson = saved["hutchinson"]
                valid = saved["valid"]
                states = saved["states"]
            expected_centers = 1024 if system == "ieee118_acpf" else 512
            if (manifest["dataset_sha256"] != geometry_dataset_sha or
                    manifest["response_bank_sha256"] != sha(bank_path) or
                    not manifest["center_indices_train_only"] or
                    len(indices) != expected_centers or
                    not set(indices.tolist()).issubset(train) or
                    set(indices.tolist()) & val or set(indices.tolist()) & test or
                    directions.shape != (expected_centers, 8, len(directions[0, 0])) or
                    scores.shape != (expected_centers, 4, 8) or
                    hutchinson.shape[0] != expected_centers or
                    hutchinson.shape[1] != 8 or
                    not np.allclose(states, z_original[indices], rtol=0, atol=1e-12) or
                    not valid.all()):
                raise ValueError(f"geometry bank or construction budget differs: {system}/{bank}")
            bank_budget.append({"system": system, "bank_seed": bank,
                                "centers": expected_centers, "scales": 4,
                                "directions_per_center": 8,
                                "hutchinson_per_center": int(hutchinson.shape[1]),
                                "model_dataset_sha256": dataset_sha,
                                "geometry_dataset_sha256": geometry_dataset_sha,
                                "response_bank_sha256": sha(bank_path)})
            source_hashes[f"response_bank/{system}/{bank}"] = sha(bank_path)
            for seed in SEEDS:
                baseline_path = (root / "rebuttal_runs/E01" / system / activation /
                                 "legacy_baseline" / str(seed) / "metrics.json")
                baseline = json.loads(baseline_path.read_text())
                if (baseline["protocol_id"] != "LEGACY_MAIN_RIDGE" or
                        baseline["dataset_sha256"] != dataset_sha or
                        baseline["replayed_mse_std"] <= 0 or
                        baseline["replayed_residual_norm_mean"] <= 0):
                    raise ValueError(f"paired baseline is invalid: {baseline_path}")
                model = indexed[(system, bank, seed)]
                mse_gain = ((baseline["replayed_mse_std"] - model["replayed_test_mse"]) /
                            baseline["replayed_mse_std"])
                residual_gain = ((baseline["replayed_residual_norm_mean"] -
                                  model["physical_residual_mean"]) /
                                 baseline["replayed_residual_norm_mean"])
                rows.append({"system": system, "activation": activation,
                             "bank_seed": bank, "train_seed": seed,
                             "baseline_mse": baseline["replayed_mse_std"],
                             "model_mse": model["replayed_test_mse"],
                             "paired_mse_gain_fraction": mse_gain,
                             "baseline_residual": baseline["replayed_residual_norm_mean"],
                             "model_residual": model["physical_residual_mean"],
                             "paired_residual_gain_fraction": residual_gain,
                             "baseline_metrics_sha256": sha(baseline_path),
                             "model_checkpoint_sha256": model["checkpoint_sha256"]})
    if len(rows) != 27 or len(bank_budget) != 9:
        raise ValueError("paired center-bank comparison is incomplete")
    by_bank = []
    for system in ACTIVATIONS:
        for bank in BANKS:
            selected = [r for r in rows if r["system"] == system and r["bank_seed"] == bank]
            by_bank.append({"system": system, "bank_seed": bank,
                            "seed_count": len(selected),
                            "mse_gain_mean_pct": 100 * statistics.mean(
                                r["paired_mse_gain_fraction"] for r in selected),
                            "mse_gain_sample_sd_pct": 100 * statistics.stdev(
                                r["paired_mse_gain_fraction"] for r in selected),
                            "mse_win_count": sum(r["paired_mse_gain_fraction"] > 0 for r in selected),
                            "residual_gain_mean_pct": 100 * statistics.mean(
                                r["paired_residual_gain_fraction"] for r in selected),
                            "residual_win_count": sum(
                                r["paired_residual_gain_fraction"] > 0 for r in selected)})
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"status": "PASS_27_PAIRED_LEGACY_CENTER_BANK_GAINS",
              "rows": len(rows), "banks": len(by_bank),
              "all_mse_gains_positive": all(r["paired_mse_gain_fraction"] > 0 for r in rows),
              "all_residual_gains_positive": all(r["paired_residual_gain_fraction"] > 0 for r in rows),
              "by_bank": by_bank, "construction_budget": bank_budget,
              "test_used_for_selection": False,
              "paper_faithful_result": False,
              "source_sha256": source_hashes,
              "output_table_sha256": sha(table),
              "code_sha256": sha(Path(__file__)),
              "boundary": "Paired prediction and residual gains are for the executed anchor-only legacy path. Equal center/direction/probe counts and frozen supervised splits do not certify the submitted layer-wise rho/pi mechanism."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root, args.out, args.table)
    print(json.dumps({"status": result["status"],
                      "all_mse_gains_positive": result["all_mse_gains_positive"],
                      "all_residual_gains_positive": result["all_residual_gains_positive"],
                      "by_bank": result["by_bank"]}, indent=2))


if __name__ == "__main__":
    main()
