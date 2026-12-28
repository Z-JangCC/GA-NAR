"""Audit implicit-response and equilibrium consistency beyond residual mean."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.run_abok_q3_cross_sample import STEMS, model_for_variant
from rebuttal.run_abok_shallow_water_extension import source_system


PROTOCOL = "ABOK_PHYSICAL_CONSISTENCY_V1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_bank(root: Path, source_root: Path, lock: dict, lock_path: Path,
               system_name: str, out: Path) -> dict:
    path = out / system_name / "probes.npz"
    manifest_path = out / system_name / "probe_manifest.json"
    base_path = root / "configs" / (STEMS[system_name] + ".json")
    base = json.loads(base_path.read_text())
    dataset_path = root / "rebuttal_runs" / base["protocol_id"] / "dataset.npz"
    if path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (manifest["source_sha256"]["probes"] != sha(path) or
                manifest["source_sha256"]["lock"] != sha(lock_path) or
                manifest["source_sha256"]["dataset"] != sha(dataset_path)):
            raise ValueError(f"Physics probe bank changed: {system_name}")
        return manifest
    system = source_system(source_root, base)
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q_test, z_test = dataset["q_test"], dataset["z_test"]
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
    rng = np.random.default_rng(lock["test_index_seed"] + list(STEMS).index(system_name))
    order = rng.permutation(len(q_test))
    jvp_ids = order[:lock["jvp_test_inputs"]]
    correction_ids = order[lock["jvp_test_inputs"]:
                           lock["jvp_test_inputs"] + lock["newton_correction_test_inputs"]]
    if len(correction_ids) != lock["newton_correction_test_inputs"]:
        raise ValueError("Insufficient physical test inputs")
    direction_rng = np.random.default_rng(lock["direction_seed"] +
                                           list(STEMS).index(system_name))
    directions = direction_rng.normal(size=(len(jvp_ids),
                                            lock["jvp_directions_per_input"], q_test.shape[1]))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    physical_jvp = np.empty((len(jvp_ids), directions.shape[1], z_test.shape[1]))
    maximum_equilibrium_residual = 0.0
    for local, index in enumerate(jvp_ids):
        q, z = q_test[index], z_test[index]
        maximum_equilibrium_residual = max(maximum_equilibrium_residual,
                                           float(np.max(np.abs(system.residual(z, q)))))
        jacobian_state = system.state_jacobian(z, q)
        jacobian_parameter = system.parameter_jacobian(z, q)
        for probe, direction in enumerate(directions[local]):
            rhs = -jacobian_parameter @ (q_scale * direction)
            physical_jvp[local, probe] = np.linalg.solve(jacobian_state, rhs) / z_scale
    if maximum_equilibrium_residual > 1e-8 or not np.isfinite(physical_jvp).all():
        raise ValueError(f"Physical JVP probes invalid: {system_name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, jvp_test_indices=jvp_ids,
                        correction_test_indices=correction_ids,
                        directions_std=directions, physical_jvp_std=physical_jvp)
    manifest = {"system": system_name,
                "jvp_test_inputs": len(jvp_ids),
                "jvp_directions_per_input": directions.shape[1],
                "correction_test_inputs": len(correction_ids),
                "max_true_equilibrium_residual": maximum_equilibrium_residual,
                "source_sha256": {"lock": sha(lock_path),
                                  "system_config": sha(base_path),
                                  "dataset": sha(dataset_path),
                                  "probes": sha(path)},
                "test_used_for_selection": False}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def evaluate_model(root: Path, source_root: Path, config: dict, system_name: str,
                   probe_path: Path, variant: str, bank_seed: int | None,
                   seed: int) -> dict:
    torch.set_num_threads(1)
    system = source_system(source_root, config)
    base = root / "rebuttal_runs" / config["protocol_id"]
    with np.load(base / "dataset.npz", allow_pickle=False) as dataset:
        data = {key: dataset[key] for key in dataset.files}
    with np.load(probe_path, allow_pickle=False) as probes:
        jvp_ids = probes["jvp_test_indices"].astype(int)
        correction_ids = probes["correction_test_indices"].astype(int)
        directions = probes["directions_std"]
        physical_jvp = probes["physical_jvp_std"]
    bank = None
    model_dir = base / "runs" / variant
    if bank_seed is not None:
        with np.load(base / "geometry" / f"bank_{bank_seed}.npz",
                     allow_pickle=False) as geometry:
            bank = {key: geometry[key] for key in geometry.files}
        bank["bank_seed"] = bank_seed
        model_dir /= str(bank_seed)
    model_dir /= str(seed)
    checkpoint_path = model_dir / "checkpoint.pt"
    source_metrics = json.loads((model_dir / "metrics.json").read_text())
    if source_metrics["checkpoint_sha256"] != sha(checkpoint_path):
        raise ValueError(f"Physical-consistency checkpoint changed: {checkpoint_path}")
    model = model_for_variant(config, data["q_test"].shape[1],
                              data["z_test"].shape[1], variant, bank, seed)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.float().eval()
    x = ((data["q_test"] - data["q_mean"]) / data["q_scale"]).astype(np.float32)
    errors, cosines = [], []
    for local, index in enumerate(jvp_ids):
        sample = torch.as_tensor(x[index:index + 1])
        for probe, direction in enumerate(directions[local]):
            vector = torch.as_tensor(direction[None, :], dtype=torch.float32)
            with torch.enable_grad():
                _, derivative = torch.autograd.functional.jvp(
                    model, (sample,), (vector,), create_graph=False, strict=False)
            predicted = derivative.detach().numpy().reshape(-1).astype(np.float64)
            physical = physical_jvp[local, probe]
            errors.append((predicted - physical) ** 2)
            cosines.append(float(np.dot(predicted, physical) /
                                 max(np.linalg.norm(predicted) *
                                     np.linalg.norm(physical), 1e-12)))
    relative_jvp_rmse = float(np.sqrt(np.sum(errors) /
                               np.sum(physical_jvp ** 2)))
    q_correction = data["q_test"][correction_ids]
    with torch.no_grad():
        prediction_std = model(torch.as_tensor(x[correction_ids])).numpy()
    prediction = (prediction_std * data["z_scale"] + data["z_mean"]).astype(np.float64)
    correction, residuals = [], []
    feasibility = []
    for state, q in zip(prediction, q_correction):
        residual = system.residual(state, q)
        step = np.linalg.solve(system.state_jacobian(state, q), residual)
        correction.append(step / data["z_scale"])
        residuals.append(float(np.linalg.norm(residual) / math.sqrt(len(state))))
        if system_name == "shallow_water_2d":
            feasibility.append(float(np.min(1.0 + state) > 0))
        elif system_name == "reaction_transport_5x5":
            feasibility.append(float(np.min(state) >= 0))
    correction_rms = float(np.sqrt(np.mean(np.asarray(correction) ** 2)))
    return {"system": system_name, "variant": variant,
            "bank_seed": bank_seed, "train_seed": seed,
            "relative_implicit_jvp_rmse": relative_jvp_rmse,
            "mean_jvp_cosine": statistics.mean(cosines),
            "newton_correction_standardized_rms": correction_rms,
            "physical_residual_rms_mean": statistics.mean(residuals),
            "feasibility_rate": statistics.mean(feasibility) if feasibility else None,
            "source_checkpoint_sha256": sha(checkpoint_path),
            "source_probe_sha256": sha(probe_path),
            "test_used_for_selection": False}


def evaluate(root: Path, source_root: Path, lock: dict, lock_path: Path,
             out: Path, table: Path, report: Path) -> dict:
    preparation = json.loads((out / "prepare_summary.json").read_text())
    if (preparation["status"] != "PASS_LOCKED_PHYSICAL_CONSISTENCY_PROBES" or
            {row["system"] for row in preparation["systems"]} != set(lock["systems"])):
        raise ValueError("Physical consistency probe matrix incomplete")
    rows, summaries = [], []
    for system_name in lock["systems"]:
        config_path = root / "configs" / (STEMS[system_name] + ".json")
        config = json.loads(config_path.read_text())
        probe_path = out / system_name / "probes.npz"
        manifest = json.loads((out / system_name / "probe_manifest.json").read_text())
        if (manifest["source_sha256"]["lock"] != sha(lock_path) or
                manifest["source_sha256"]["probes"] != sha(probe_path) or
                manifest["source_sha256"]["system_config"] != sha(config_path)):
            raise ValueError(f"Physical probe provenance differs: {system_name}")
        local = []
        for variant in ("pm", "geometry", "labels"):
            banks = [None] if variant == "pm" else lock["bank_seeds"]
            for bank_seed in banks:
                for seed in lock["train_seeds"]:
                    folder = out / system_name / variant
                    if bank_seed is not None:
                        folder /= str(bank_seed)
                    folder /= str(seed)
                    path = folder / "metrics.json"
                    if path.exists():
                        row = json.loads(path.read_text())
                        if row["source_probe_sha256"] != sha(probe_path):
                            raise ValueError(f"Existing physics metric probe differs: {path}")
                    else:
                        row = evaluate_model(root, source_root, config, system_name,
                                             probe_path, variant, bank_seed, seed)
                        folder.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps(row, indent=2) + "\n")
                    rows.append(row)
                    local.append(row)
                    print(json.dumps({"system": system_name, "variant": variant,
                                      "bank": bank_seed, "seed": seed,
                                      "jvp_rmse": row["relative_implicit_jvp_rmse"]}),
                          flush=True)
        summary = {"system": system_name,
                   "jvp_test_inputs": lock["jvp_test_inputs"],
                   "jvp_directions": lock["jvp_directions_per_input"],
                   "correction_test_inputs": lock["newton_correction_test_inputs"]}
        for variant in ("pm", "geometry", "labels"):
            selected = [row for row in local if row["variant"] == variant]
            if len(selected) != (3 if variant == "pm" else 9):
                raise ValueError(f"Physical metric run matrix incomplete: {system_name}/{variant}")
            for metric in ("relative_implicit_jvp_rmse", "mean_jvp_cosine",
                           "newton_correction_standardized_rms",
                           "physical_residual_rms_mean"):
                if variant == "pm":
                    values = [row[metric] for row in selected]
                else:
                    values = [statistics.mean(row[metric] for row in selected
                                              if row["bank_seed"] == bank)
                              for bank in lock["bank_seeds"]]
                summary[f"{variant}_{metric}_mean"] = statistics.mean(values)
                summary[f"{variant}_{metric}_sample_sd"] = statistics.stdev(values)
            feasible = [row["feasibility_rate"] for row in selected
                        if row["feasibility_rate"] is not None]
            summary[f"{variant}_feasibility_rate_mean"] = (
                statistics.mean(feasible) if feasible else None)
        for metric in ("relative_implicit_jvp_rmse",
                       "newton_correction_standardized_rms",
                       "physical_residual_rms_mean"):
            summary[f"geometry_vs_labels_{metric}_gain_pct"] = 100 * (
                1 - summary[f"geometry_{metric}_mean"] /
                summary[f"labels_{metric}_mean"])
        summaries.append(summary)
    if len(rows) != 105:
        raise ValueError("Physical metric matrix must contain 105 evaluations")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# ABok Physical-Consistency Metrics Beyond Pointwise Residual", "",
             "All five systems, three geometry banks and training seeds 0/1/2 are",
             "included. The test indices and standardized input directions were locked",
             "before model evaluation. The physical directional response is computed",
             "by the implicit-function theorem at the true equilibrium state:",
             "`-F_z^{-1} F_q v`. The model directional response uses an automatic",
             "JVP. Relative JVP RMSE and Newton correction are smaller-is-better;",
             "cosine is larger-is-better. Newton correction is the standardized",
             "RMS norm of `F_z(pred,q)^{-1} F(pred,q)` on separate held-out inputs.",
             "All mean±sample SD values for geometry/labels are across three bank means.",
             "", "| System | PM JVP err. | Geometry JVP err.±SD | Labels JVP err.±SD | Geometry vs labels JVP gain (%) | Geometry/labels JVP cosine | Geometry/labels Newton correction | Geometry/labels residual |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append("| " + " | ".join((row["system"],
            f"{row['pm_relative_implicit_jvp_rmse_mean']:.5g}",
            f"{row['geometry_relative_implicit_jvp_rmse_mean']:.5g}±"
            f"{row['geometry_relative_implicit_jvp_rmse_sample_sd']:.3g}",
            f"{row['labels_relative_implicit_jvp_rmse_mean']:.5g}±"
            f"{row['labels_relative_implicit_jvp_rmse_sample_sd']:.3g}",
            f"{row['geometry_vs_labels_relative_implicit_jvp_rmse_gain_pct']:.2f}",
            f"{row['geometry_mean_jvp_cosine_mean']:.4f}/"
            f"{row['labels_mean_jvp_cosine_mean']:.4f}",
            f"{row['geometry_newton_correction_standardized_rms_mean']:.5g}/"
            f"{row['labels_newton_correction_standardized_rms_mean']:.5g}",
            f"{row['geometry_physical_residual_rms_mean_mean']:.5g}/"
            f"{row['labels_physical_residual_rms_mean_mean']:.5g}")) + " |")
    lines.extend(["", "These metrics test distinct aspects of physical consistency;",
                  "none can be inferred solely from test MSE. A physical descriptor's",
                  "use does not guarantee lower directional error, Newton correction",
                  "or residual; all variants and systems are retained in the CSV.", ""])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines))
    result = {"status": "PASS_LOCKED_FIVE_SYSTEM_PHYSICAL_CONSISTENCY_REPLAY",
              "protocol_id": PROTOCOL, "systems": summaries,
              "model_evaluations": len(rows),
              "geometry_jvp_better_systems": sum(
                  row["geometry_vs_labels_relative_implicit_jvp_rmse_gain_pct"] > 0
                  for row in summaries),
              "geometry_newton_better_systems": sum(
                  row["geometry_vs_labels_newton_correction_standardized_rms_gain_pct"] > 0
                  for row in summaries),
              "geometry_residual_better_systems": sum(
                  row["geometry_vs_labels_physical_residual_rms_mean_gain_pct"] > 0
                  for row in summaries),
              "test_used_for_selection": False,
              "source_sha256": {"lock": sha(lock_path), "code": sha(Path(__file__)),
                                "table": sha(table), "report": sha(report)}}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "evaluate", "all"), default="all")
    args = parser.parse_args()
    root, source_root, config_path, table, report = (path.resolve() for path in
        (args.root, args.source_root, args.config, args.table, args.report))
    lock = json.loads(config_path.read_text())
    if (lock["protocol_id"] != PROTOCOL or
            lock["systems"] != list(STEMS) or
            lock["model_protocols"] != ["original_96_center"] or
            lock["bank_seeds"] != [101, 202, 303] or
            lock["train_seeds"] != [0, 1, 2] or
            lock["jvp_test_inputs"] != 24 or
            lock["jvp_directions_per_input"] != 4 or
            lock["newton_correction_test_inputs"] != 128 or
            lock["test_used_for_selection"]):
        raise ValueError("Physical consistency protocol lock differs")
    out = root / "rebuttal_runs" / PROTOCOL
    if args.stage in ("prepare", "all"):
        prepared = [probe_bank(root, source_root, lock, config_path, system, out)
                    for system in lock["systems"]]
        out.mkdir(parents=True, exist_ok=True)
        (out / "prepare_summary.json").write_text(json.dumps({
            "status": "PASS_LOCKED_PHYSICAL_CONSISTENCY_PROBES",
            "systems": prepared, "test_used_for_selection": False,
        }, indent=2) + "\n")
        print(json.dumps({"stage": "prepare", "systems": len(prepared)}))
    if args.stage in ("evaluate", "all"):
        result = evaluate(root, source_root, lock, config_path, out, table, report)
        print(json.dumps({"status": result["status"],
                          "geometry_jvp_better_systems": result["geometry_jvp_better_systems"]},
                         indent=2))


if __name__ == "__main__":
    main()
