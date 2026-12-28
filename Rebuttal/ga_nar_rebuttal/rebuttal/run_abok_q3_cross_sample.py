"""Locked cross-sample evaluation of physical geometry versus extra labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.models.baselines import MatchedActivation
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_abok_shallow_water_extension import random_projector, source_system


PROTOCOL = "ABOK_Q3_CROSS_SAMPLE_V1"
STEMS = {
    "shallow_water_2d": "abok_shallow_water_extension_v1",
    "nonlinear_resistor_4x4": "abok_nonlinear_resistor_extension_v1",
    "allen_cahn_2d": "abok_allen_cahn_extension_v1",
    "reaction_transport_5x5": "abok_reaction_transport_extension_v1",
    "hydraulic_pipe_8x8": "abok_hydraulic_pipe_extension_v1",
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def scenario_inputs(system, system_name: str, spec: dict, count: int,
                    seed: int) -> np.ndarray:
    inputs = np.asarray(system.sample_parameters(count, seed=seed), dtype=np.float64).copy()
    grouped = system_name in ("nonlinear_resistor_4x4", "reaction_transport_5x5",
                               "hydraulic_pipe_8x8")
    if "control_gain" in spec:
        limit = inputs.shape[1] - 4 if grouped else inputs.shape[1]
        inputs[:, :limit] *= spec["control_gain"]
    if "dominant_group_absolute_value" in spec:
        if not grouped:
            raise ValueError(f"No regional controls in {system_name}")
        groups = np.argmax(np.abs(inputs[:, -4:]), axis=1)
        rows = np.arange(count)
        columns = inputs.shape[1] - 4 + groups
        signs = np.where(inputs[rows, columns] < 0, -1.0, 1.0)
        inputs[rows, columns] = signs * spec["dominant_group_absolute_value"]
    return inputs


def prepare(root: Path, source_root: Path, lock: dict,
            config_path: Path, out: Path) -> list[dict]:
    rows = []
    for scenario, spec in lock["scenarios"].items():
        for system_name in spec["systems"]:
            base_path = root / "configs" / (STEMS[system_name] + ".json")
            base = json.loads(base_path.read_text())
            system = source_system(source_root, base)
            q = scenario_inputs(system, system_name, spec, lock["test_count"],
                                lock["sample_seed"] + list(STEMS).index(system_name))
            with np.load(root / "rebuttal_runs" / base["protocol_id"] /
                         "dataset.npz", allow_pickle=False) as original:
                old = [original[f"q_{part}"] for part in ("train", "val", "test")]
            q_rows = set(map(tuple, q))
            if any(q_rows.intersection(map(tuple, part)) for part in old):
                raise ValueError(f"Cross-sample inputs overlap old splits: {system_name}")
            started = time.perf_counter()
            z = system.solve_states(q)
            wall = time.perf_counter() - started
            residual = np.asarray([np.max(np.abs(system.residual(state, sample)))
                                   for state, sample in zip(z, q)])
            if (not np.isfinite(z).all() or
                    not np.isfinite(residual).all() or residual.max() > 1e-8):
                raise ValueError(f"Cross-sample physical solves failed: {system_name}/{scenario}")
            folder = out / system_name / scenario
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "test.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as previous:
                    if not (np.array_equal(previous["q"], q) and
                            np.allclose(previous["z"], z, rtol=0, atol=1e-8)):
                        raise ValueError(f"Existing cross-sample cohort differs: {path}")
            else:
                np.savez_compressed(path, q=q, z=z)
            manifest = {"system": system_name, "scenario": scenario,
                        "count": len(q), "solve_sec": wall,
                        "max_physical_residual": float(residual.max()),
                        "test_used_for_selection": False,
                        "source_sha256": {"lock": sha(config_path),
                                          "system_config": sha(base_path),
                                          "test": sha(path)}}
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            rows.append(manifest)
    (out / "prepare_summary.json").write_text(json.dumps({
        "status": "PASS_LOCKED_CROSS_SAMPLE_PHYSICAL_HOLDOUTS",
        "cohorts": rows, "test_used_for_selection": False,
    }, indent=2) + "\n")
    return rows


def model_for_variant(config: dict, input_dim: int, output_dim: int,
                      variant: str, bank: dict | None, seed: int):
    if variant == "pm":
        return MatchedActivation(input_dim, output_dim, config["activation"],
                                 hidden_dim=config["hidden_dim"],
                                 ff_width=config["ff_width"],
                                 blocks=config["layers"])
    projector = (bank["projector"] if variant == "geometry" else
                 random_projector(input_dim, int(bank["rank"]),
                                  20261110 + bank["bank_seed"]))
    return PaperFaithfulGANR(input_dim, output_dim, projector,
                             config["activation"],
                             hidden_dim=config["hidden_dim"],
                             ff_width=config["ff_width"], layers=config["layers"],
                             adapter_scale=config["adapter_scale"],
                             highway_seed=20261110 + seed,
                             learnable_layer_scale=True)


def evaluate_one(root: Path, out: Path, system, config: dict,
                 system_name: str, scenario: str, q: np.ndarray, z: np.ndarray,
                 stats: dict, variant: str, bank_seed: int | None, seed: int) -> dict:
    torch.set_num_threads(1)
    base = root / "rebuttal_runs" / config["protocol_id"]
    model_dir = base / "runs" / variant
    bank = None
    if bank_seed is not None:
        model_dir /= str(bank_seed)
        with np.load(base / "geometry" / f"bank_{bank_seed}.npz",
                     allow_pickle=False) as saved:
            bank = {key: saved[key] for key in saved.files}
        bank["bank_seed"] = bank_seed
    model_dir /= str(seed)
    checkpoint_path = model_dir / "checkpoint.pt"
    source_metrics = json.loads((model_dir / "metrics.json").read_text())
    if source_metrics["checkpoint_sha256"] != sha(checkpoint_path):
        raise ValueError(f"Checkpoint changed: {checkpoint_path}")
    model = model_for_variant(config, q.shape[1], z.shape[1],
                              variant, bank, seed)
    saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(saved["state_dict"], strict=True)
    model.float().eval()
    x = ((q - stats["q_mean"]) / stats["q_scale"]).astype(np.float32)
    y = ((z - stats["z_mean"]) / stats["z_scale"]).astype(np.float32)
    with torch.no_grad():
        prediction = np.concatenate([
            model(torch.as_tensor(x[start:start + 256])).numpy()
            for start in range(0, len(x), 256)])
    mse = float(np.mean((prediction - y) ** 2))
    physical = prediction * stats["z_scale"] + stats["z_mean"]
    residual = float(np.mean([np.linalg.norm(system.residual(state, sample)) /
                              math.sqrt(z.shape[1]) for state, sample in zip(physical, q)]))
    folder = out / system_name / scenario / variant
    if bank_seed is not None:
        folder /= str(bank_seed)
    folder /= str(seed)
    folder.mkdir(parents=True, exist_ok=True)
    prediction_path = folder / "predictions.npz"
    np.savez_compressed(prediction_path, prediction_std=prediction,
                        physical_prediction=physical)
    row = {"system": system_name, "scenario": scenario,
           "variant": variant, "bank_seed": bank_seed,
           "train_seed": seed, "test_count": len(q),
           "standardized_test_mse": mse,
           "physical_residual_rms_mean": residual,
           "checkpoint_sha256": sha(checkpoint_path),
           "prediction_sha256": sha(prediction_path),
           "test_sha256": sha(out / system_name / scenario / "test.npz"),
           "test_used_for_selection": False}
    (folder / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
    return row


def evaluate(root: Path, source_root: Path, lock: dict,
             config_path: Path, out: Path, table: Path, report: Path) -> dict:
    prepared = json.loads((out / "prepare_summary.json").read_text())
    expected = [(system, scenario) for scenario, spec in lock["scenarios"].items()
                for system in spec["systems"]]
    if (prepared["status"] != "PASS_LOCKED_CROSS_SAMPLE_PHYSICAL_HOLDOUTS" or
            {(row["system"], row["scenario"]) for row in prepared["cohorts"]} !=
            set(expected)):
        raise ValueError("Cross-sample physical holdouts incomplete")
    rows, summaries = [], []
    for system_name, scenario in expected:
        base_path = root / "configs" / (STEMS[system_name] + ".json")
        config = json.loads(base_path.read_text())
        base = root / "rebuttal_runs" / config["protocol_id"]
        system = source_system(source_root, config)
        holdout_path = out / system_name / scenario / "test.npz"
        manifest = json.loads((out / system_name / scenario / "manifest.json").read_text())
        if (manifest["source_sha256"]["test"] != sha(holdout_path) or
                manifest["source_sha256"]["lock"] != sha(config_path) or
                manifest["source_sha256"]["system_config"] != sha(base_path)):
            raise ValueError(f"Cross-sample inputs changed: {system_name}/{scenario}")
        with np.load(holdout_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        with np.load(base / "dataset.npz", allow_pickle=False) as data:
            stats = {key: data[key] for key in
                     ("q_mean", "q_scale", "z_mean", "z_scale")}
        current = []
        for variant in ("pm", "geometry", "labels"):
            for bank_seed in ([None] if variant == "pm" else lock["bank_seeds"]):
                for seed in lock["train_seeds"]:
                    folder = out / system_name / scenario / variant
                    if bank_seed is not None:
                        folder /= str(bank_seed)
                    folder /= str(seed)
                    metrics_path = folder / "metrics.json"
                    if metrics_path.is_file():
                        row = json.loads(metrics_path.read_text())
                        if (row["prediction_sha256"] != sha(folder / "predictions.npz") or
                                row["test_sha256"] != sha(holdout_path)):
                            raise ValueError(f"Cross-sample replay changed: {metrics_path}")
                    else:
                        row = evaluate_one(root, out, system, config, system_name,
                                           scenario, q, z, stats, variant, bank_seed, seed)
                    current.append(row)
                    rows.append(row)
                    print(json.dumps({"system": system_name, "scenario": scenario,
                                      "variant": variant, "bank": bank_seed,
                                      "seed": seed, "mse": row["standardized_test_mse"]}),
                          flush=True)
        pm = [row for row in current if row["variant"] == "pm"]
        if len(pm) != 3 or len(current) != 21:
            raise ValueError(f"Cross-sample run matrix incomplete: {system_name}/{scenario}")
        by_seed_pm = {row["train_seed"]: row for row in pm}
        summary = {"system": system_name, "scenario": scenario,
                   "test_count": len(q), "physical_test_generation_sec": manifest["solve_sec"],
                   "physical_test_max_residual": manifest["max_physical_residual"],
                   "pm_mse_mean": statistics.mean(row["standardized_test_mse"] for row in pm),
                   "pm_residual_mean": statistics.mean(row["physical_residual_rms_mean"]
                                                        for row in pm)}
        for variant in ("geometry", "labels"):
            variant_rows = [row for row in current if row["variant"] == variant]
            bank_means = []
            for bank_seed in lock["bank_seeds"]:
                bank_rows = [row for row in variant_rows if row["bank_seed"] == bank_seed]
                if len(bank_rows) != 3:
                    raise ValueError(f"Missing bank/seed pair: {system_name}/{scenario}/{variant}")
                bank_means.append({"bank_seed": bank_seed,
                                   "mse": statistics.mean(row["standardized_test_mse"]
                                                          for row in bank_rows),
                                   "residual": statistics.mean(row["physical_residual_rms_mean"]
                                                               for row in bank_rows)})
            summary[f"{variant}_mse_mean"] = statistics.mean(row["mse"] for row in bank_means)
            summary[f"{variant}_mse_bank_sd"] = statistics.stdev(row["mse"] for row in bank_means)
            summary[f"{variant}_residual_mean"] = statistics.mean(row["residual"]
                                                                    for row in bank_means)
            summary[f"{variant}_residual_bank_sd"] = statistics.stdev(
                row["residual"] for row in bank_means)
            summary[f"{variant}_paired_mse_gains_vs_pm"] = sum(
                row["standardized_test_mse"] <
                by_seed_pm[row["train_seed"]]["standardized_test_mse"]
                for row in variant_rows)
            summary[f"{variant}_paired_residual_gains_vs_pm"] = sum(
                row["physical_residual_rms_mean"] <
                by_seed_pm[row["train_seed"]]["physical_residual_rms_mean"]
                for row in variant_rows)
        summary["geometry_vs_labels_mse_gain_pct"] = 100 * (
            1 - summary["geometry_mse_mean"] / summary["labels_mse_mean"])
        summary["geometry_vs_labels_residual_gain_pct"] = 100 * (
            1 - summary["geometry_residual_mean"] / summary["labels_residual_mean"])
        summaries.append(summary)
    if len(rows) != 21 * len(expected):
        raise ValueError("Cross-sample run count differs from lock")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md = ["# ABok Q3 Cross-Sample Physical-Generalization Test", "",
          "All systems/scenarios were locked before evaluating any checkpoint. Each",
          "scenario has 512 fresh physical solves, three train seeds and three fixed",
          "geometry banks; PM, geometry and extra-label models use the same inputs.",
          "MSE is standardized by the original training statistics. Physical residual",
          "is evaluated with the corresponding governing equations. Mean±sample SD",
          "for geometry and labels is across the three bank means.", "",
          "| System | Scenario | PM MSE | Geometry MSE±bank SD | Extra-label MSE±bank SD | Geometry vs labels MSE gain (%) | PM residual | Geometry residual±bank SD | Extra-label residual±bank SD | Geometry vs labels residual gain (%) |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        md.append("| " + " | ".join((row["system"], row["scenario"],
            f"{row['pm_mse_mean']:.6g}",
            f"{row['geometry_mse_mean']:.6g}±{row['geometry_mse_bank_sd']:.3g}",
            f"{row['labels_mse_mean']:.6g}±{row['labels_mse_bank_sd']:.3g}",
            f"{row['geometry_vs_labels_mse_gain_pct']:.2f}",
            f"{row['pm_residual_mean']:.6g}",
            f"{row['geometry_residual_mean']:.6g}±{row['geometry_residual_bank_sd']:.3g}",
            f"{row['labels_residual_mean']:.6g}±{row['labels_residual_bank_sd']:.3g}",
            f"{row['geometry_vs_labels_residual_gain_pct']:.2f}")) + " |")
    md.extend(["", "A positive gain means geometry has lower error than extra labels.",
               "The original training/model-selection protocols are unchanged; only the",
               "fresh test population shifts. No scenario or bank is selected by outcome.",
               "The budget comparison continues to use measured training-time physical",
               "construction versus label-generation cost; new test solves are evaluation",
               "cost shared by both arms.", ""])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(md))
    result = {"status": "PASS_LOCKED_Q3_CROSS_SAMPLE_ALL_SCENARIOS_REPLAYED",
              "protocol_id": PROTOCOL, "scenarios": summaries,
              "scenario_count": len(summaries), "model_evaluations": len(rows),
              "test_used_for_selection": False,
              "geometry_mse_better_scenarios": sum(
                  row["geometry_vs_labels_mse_gain_pct"] > 0 for row in summaries),
              "geometry_residual_better_scenarios": sum(
                  row["geometry_vs_labels_residual_gain_pct"] > 0 for row in summaries),
              "source_sha256": {"lock": sha(config_path), "code": sha(Path(__file__)),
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
    if (lock["protocol_id"] != PROTOCOL or lock["bank_seeds"] != [101, 202, 303] or
            lock["train_seeds"] != [0, 1, 2] or lock["test_count"] != 512 or
            lock["test_used_for_selection"] or
            set(lock["system_protocols"]) != set(STEMS)):
        raise ValueError("Cross-sample protocol lock differs")
    out = root / "rebuttal_runs" / PROTOCOL
    if args.stage in ("prepare", "all"):
        rows = prepare(root, source_root, lock, config_path, out)
        print(json.dumps({"stage": "prepare", "cohorts": len(rows)}), flush=True)
    if args.stage in ("evaluate", "all"):
        result = evaluate(root, source_root, lock, config_path, out, table, report)
        print(json.dumps({"status": result["status"],
                          "scenarios": result["scenario_count"],
                          "geometry_mse_better_scenarios": result["geometry_mse_better_scenarios"]},
                         indent=2))


if __name__ == "__main__":
    main()
