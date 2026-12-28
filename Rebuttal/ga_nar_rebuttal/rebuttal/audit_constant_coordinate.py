"""Audit a near-constant IEEE state retained despite Appendix A.1 wording."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from ganar.solvers.continuation import continue_from_center
from ganar.systems import IEEE118ACPowerFlow


ACTIVATIONS = ("relu", "gelu", "silu", "mish", "softplus", "swiglu")
CHANNEL = 121
PROBE_SEED = 20261107
SOLUTION_STEPS = (1e-3, 1e-4, 1e-5)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def relative(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b) /
                 (np.linalg.norm(a) + np.linalg.norm(b) + 1e-12))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_root.resolve()
    runs = args.runs.resolve()
    output = args.out.resolve()
    workspace = Path(__file__).resolve().parents[3]
    dataset_path = source / "data_store/processed/ieee118_acpf/dataset.npz"
    geometry_path = source / "data_store/geometry/ieee118_acpf/geometry.npz"
    with np.load(dataset_path) as data, np.load(geometry_path) as geometry:
        z = data["z"]
        train = data["train"]
        test = data["test"]
        q_scale = data["q_scale"]
        z_mean = data["z_mean"]
        z_scale = data["z_scale"]
        q_centers = geometry["centers"]
        z_states = geometry["states"]
    channel_train = z[train, CHANNEL]
    physical_range = float(np.ptp(channel_train))
    robust_std = float(np.std(channel_train - channel_train[0]))
    near_constant = physical_range < 1e-12 * max(1.0, abs(float(z_mean[CHANNEL])))
    if not near_constant or not z_scale[CHANNEL] < 1e-10:
        raise ValueError("expected near-constant IEEE coordinate is absent")
    target = (z[test] - z_mean) / z_scale
    rows = []
    for activation in ACTIVATIONS:
        for seed in range(3):
            pair = {}
            for variant in ("legacy_baseline", "legacy_ganar"):
                folder = runs / "E01/ieee118_acpf" / activation / variant / str(seed)
                vectors_path = folder / "predictions_test.npz"
                manifest = json.loads((folder / "artifact_manifest.json").read_text())
                if sha(vectors_path) != manifest["vectors_sha256"]:
                    raise ValueError(f"prediction vectors changed: {vectors_path}")
                with np.load(vectors_path) as vectors:
                    if not np.array_equal(vectors["test_index"], test):
                        raise ValueError(f"test split changed: {vectors_path}")
                    prediction = vectors["prediction_std"]
                error_by_channel = np.mean((prediction - target) ** 2, axis=0)
                pair[variant] = {"full_mse": float(np.mean(error_by_channel)),
                                 "omit_channel_mse": float(np.mean(np.delete(error_by_channel, CHANNEL))),
                                 "channel_mse": float(error_by_channel[CHANNEL]),
                                 "channel_fraction_of_total_error": float(error_by_channel[CHANNEL] /
                                                                          np.sum(error_by_channel)),
                                 "vectors_sha256": sha(vectors_path)}
            base, ganr = pair["legacy_baseline"], pair["legacy_ganar"]
            rows.append({"activation": activation, "seed": seed,
                         "channel": CHANNEL, "physical_bus_number": 9,
                         "train_unique_floats": len(np.unique(channel_train)),
                         "physical_train_range": physical_range,
                         "robust_centered_train_std": robust_std,
                         "archived_z_scale": float(z_scale[CHANNEL]),
                         "baseline_full_mse": base["full_mse"],
                         "legacy_ganar_full_mse": ganr["full_mse"],
                         "baseline_mse_omitting_channel_posthoc": base["omit_channel_mse"],
                         "legacy_ganar_mse_omitting_channel_posthoc": ganr["omit_channel_mse"],
                         "baseline_channel_error_fraction": base["channel_fraction_of_total_error"],
                         "legacy_ganar_channel_error_fraction": ganr["channel_fraction_of_total_error"],
                         "full_paired_reduction": (base["full_mse"] - ganr["full_mse"]) / base["full_mse"],
                         "posthoc_omission_paired_reduction":
                             (base["omit_channel_mse"] - ganr["omit_channel_mse"]) /
                             base["omit_channel_mse"],
                         "baseline_vectors_sha256": base["vectors_sha256"],
                         "ganar_vectors_sha256": ganr["vectors_sha256"],
                         "dataset_sha256": sha(dataset_path),
                         "status": "DIAGNOSTIC_ONLY_NO_RETRAINING"})
    system = IEEE118ACPowerFlow()
    stability_rows = []
    for state_number, index in enumerate((0, len(q_centers) // 2, len(q_centers) - 1)):
        q, state = q_centers[index], z_states[index]
        rng = np.random.default_rng(PROBE_SEED + state_number)
        direction = rng.normal(size=len(q))
        direction /= np.linalg.norm(direction)
        differences = []
        for step in SOLUTION_STEPS:
            plus, plus_ok, _ = continue_from_center(system, state, q, q + step * q_scale * direction)
            minus, minus_ok, _ = continue_from_center(system, state, q, q - step * q_scale * direction)
            if not plus_ok or not minus_ok:
                raise ValueError(f"continuation failed at center {index}, step {step}")
            differences.append((plus[-1][0] - minus[-1][0]) / (2 * step * z_scale))
        for pair_index, (first, second) in enumerate(zip(differences, differences[1:])):
            stability_rows.append({"center_index": index,
                                   "larger_step": SOLUTION_STEPS[pair_index],
                                   "smaller_step": SOLUTION_STEPS[pair_index + 1],
                                   "full_relative_difference": relative(first, second),
                                   "posthoc_omit_channel_relative_difference":
                                       relative(np.delete(first, CHANNEL), np.delete(second, CHANNEL)),
                                   "channel": CHANNEL, "dataset_sha256": sha(dataset_path),
                                   "geometry_sha256": sha(geometry_path),
                                   "status": "RETROSPECTIVE_DIAGNOSTIC_NO_GATE_PROMOTION"})
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    stability_path = output.with_name("ieee_constant_channel_jvp_stability.csv")
    write_csv(stability_path, stability_rows)
    result = {"status": "CONFIRMED_METHOD_DATA_MISMATCH",
              "channel": CHANNEL, "physical_bus_number": 9,
              "physical_train_range": physical_range,
              "robust_centered_train_std": robust_std,
              "archived_z_scale": float(z_scale[CHANNEL]),
              "near_constant_by_relative_range_rule": near_constant,
              "table3_seed_pairs": len(rows),
              "full_mse_wins": sum(row["full_paired_reduction"] > 0 for row in rows),
              "posthoc_omission_mse_wins": sum(row["posthoc_omission_paired_reduction"] > 0
                                               for row in rows),
              "channel_error_fraction_range": [
                  min(min(row["baseline_channel_error_fraction"],
                          row["legacy_ganar_channel_error_fraction"]) for row in rows),
                  max(max(row["baseline_channel_error_fraction"],
                          row["legacy_ganar_channel_error_fraction"]) for row in rows)],
              "worst_full_adjacent_jvp_difference": max(row["full_relative_difference"]
                                                         for row in stability_rows),
              "worst_posthoc_omitted_adjacent_jvp_difference": max(
                  row["posthoc_omit_channel_relative_difference"] for row in stability_rows),
              "dataset_sha256": sha(dataset_path),
              "geometry_sha256": sha(geometry_path),
              "dataset_generation_code_sha256": sha(workspace / "ganar/data/dataset.py"),
              "warning": "Post-hoc omission is a diagnostic, not a retrained or paper-compliant result"}
    output.with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
