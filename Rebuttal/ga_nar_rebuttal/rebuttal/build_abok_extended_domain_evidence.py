"""Audit the two supplementary systems and build ABok Q2/Q3 extension tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from ganar_lw_independent.models.baselines import MatchedActivation
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_abok_shallow_water_extension import random_projector, source_system


SPECS = (
    ("abok_shallow_water_extension_v1", "ABOK_SHALLOW_WATER_EXTENSION_V1"),
    ("abok_nonlinear_resistor_extension_v1", "ABOK_NONLINEAR_RESISTOR_EXTENSION_V1"),
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def mean_sd(values: list[float], digits: int = 5) -> str:
    return f"{statistics.mean(values):.{digits}g}±{statistics.stdev(values):.{digits}g}"


def no_shared_rows(left: np.ndarray, right: np.ndarray) -> bool:
    return not set(map(tuple, left)).intersection(map(tuple, right))


def replay_checkpoint(config: dict, data: dict, run_dir: Path,
                      variant: str, bank: dict | None, seed: int) -> tuple[float, float]:
    torch.set_num_threads(1)
    x_test = ((data["q_test"] - data["q_mean"]) /
              data["q_scale"]).astype(np.float64)
    input_dim, output_dim = x_test.shape[1], data["z_test"].shape[1]
    if variant == "pm":
        model = MatchedActivation(input_dim, output_dim, config["activation"],
                                  hidden_dim=config["hidden_dim"],
                                  ff_width=config["ff_width"], blocks=config["layers"])
    else:
        projector = (bank["projector"] if variant == "geometry" else
                     random_projector(input_dim, int(bank["rank"]),
                                      20261110 + bank["bank_seed"]))
        model = PaperFaithfulGANR(input_dim, output_dim, projector,
                                  config["activation"],
                                  hidden_dim=config["hidden_dim"],
                                  ff_width=config["ff_width"], layers=config["layers"],
                                  adapter_scale=config["adapter_scale"],
                                  highway_seed=20261110 + seed,
                                  learnable_layer_scale=True)
    saved_checkpoint = torch.load(run_dir / "checkpoint.pt", map_location="cpu",
                                  weights_only=True)
    model.load_state_dict(saved_checkpoint["state_dict"], strict=True)
    model.double().eval()
    batches = [torch.as_tensor(x_test[start:start + 256])
               for start in range(0, len(x_test), 256)]

    def predict() -> np.ndarray:
        with torch.no_grad():
            return np.concatenate([model(batch).numpy() for batch in batches])

    for _ in range(3):
        prediction = predict()
    with np.load(run_dir / "predictions_test.npz", allow_pickle=False) as saved:
        deviation = float(np.max(np.abs(prediction - saved["prediction_std"])))
    if deviation > 5e-5:
        raise ValueError(f"CPU checkpoint replay differs: {run_dir}: {deviation}")
    times = []
    for _ in range(10):
        started = time.perf_counter()
        predict()
        times.append(time.perf_counter() - started)
    return deviation, statistics.median(times) * 1e6 / len(x_test)


def audit_system(root: Path, source_root: Path, stem: str, protocol: str) -> dict:
    config_path = root / "configs" / (stem + ".json")
    config = json.loads(config_path.read_text())
    out = root / "rebuttal_runs" / protocol
    report_path = root / "audits" / (stem + ".json")
    report = json.loads(report_path.read_text())
    if (config["protocol_id"] != protocol or report["protocol_id"] != protocol or
            report["source_sha256"]["config"] != sha(config_path) or
            report["source_sha256"]["dataset"] != sha(out / "dataset.npz") or
            len(report["banks"]) != 3 or config["test_used_for_selection"]):
        raise ValueError(f"Supplementary protocol incomplete: {protocol}")
    system = source_system(source_root, config)
    with np.load(out / "dataset.npz", allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    if (not no_shared_rows(data["q_train"], data["q_val"]) or
            not no_shared_rows(data["q_train"], data["q_test"]) or
            not no_shared_rows(data["q_val"], data["q_test"])):
        raise ValueError(f"Supervised splits overlap: {protocol}")
    labels_path = out / "extra_labels.npz"
    labels = json.loads((out / "extra_labels.json").read_text())
    with np.load(labels_path, allow_pickle=False) as saved:
        q_extra, z_extra = saved["q"], saved["z"]
    if (labels["label_sha256"] != sha(labels_path) or
            len(q_extra) != labels["label_count"] or
            not no_shared_rows(q_extra, data["q_train"]) or
            not no_shared_rows(q_extra, data["q_val"]) or
            not no_shared_rows(q_extra, data["q_test"])):
        raise ValueError(f"Extra-label pool overlaps or differs: {protocol}")
    label_residual = max(np.max(np.abs(system.residual(z, q)))
                         for q, z in zip(q_extra, z_extra))
    if label_residual > 1e-8:
        raise ValueError(f"Extra labels fail physical residual: {protocol}")
    bank_rows = []
    for bank_seed in config["bank_seeds"]:
        bank_path = out / "geometry" / f"bank_{bank_seed}.npz"
        manifest = json.loads((out / "geometry" / f"bank_{bank_seed}.json").read_text())
        with np.load(bank_path, allow_pickle=False) as saved:
            bank = {key: saved[key] for key in saved.files}
        indices = bank["indices"].astype(int)
        if (manifest["bank_sha256"] != sha(bank_path) or
                len(indices) != config["centers_per_bank"] or
                len(np.unique(indices)) != len(indices) or
                not np.array_equal(bank["centers"], data["q_train"][indices]) or
                not np.isfinite(bank["rho"]).all() or
                not np.isfinite(bank["pi"]).all()):
            raise ValueError(f"Geometry bank invalid: {protocol}/{bank_seed}")
        bank_rows.append(manifest)
    replays = []
    for variant in ("pm", "geometry", "labels"):
        bank_seeds = [None] if variant == "pm" else config["bank_seeds"]
        for bank_seed in bank_seeds:
            for seed in config["train_seeds"]:
                run_dir = out / "runs" / variant
                if bank_seed is not None:
                    run_dir /= str(bank_seed)
                run_dir /= str(seed)
                metrics = json.loads((run_dir / "metrics.json").read_text())
                prediction_path = run_dir / "predictions_test.npz"
                bank = None
                if bank_seed is not None:
                    with np.load(out / "geometry" / f"bank_{bank_seed}.npz",
                                 allow_pickle=False) as saved:
                        bank = {key: saved[key] for key in saved.files}
                    bank["bank_seed"] = bank_seed
                deviation, inference_us = replay_checkpoint(
                    config, data, run_dir, variant, bank, seed)
                with np.load(prediction_path, allow_pickle=False) as saved:
                    prediction = saved["prediction_std"]
                    saved_residual = saved["physical_residual"]
                physical = prediction * data["z_scale"] + data["z_mean"]
                replayed_residual = np.asarray([
                    np.linalg.norm(system.residual(state, q)) / np.sqrt(len(state))
                    for state, q in zip(physical, data["q_test"])
                ])
                y_test = ((data["z_test"] - data["z_mean"]) /
                          data["z_scale"]).astype(np.float32)
                mse = float(np.mean((prediction - y_test) ** 2))
                if (metrics["checkpoint_sha256"] != sha(run_dir / "checkpoint.pt") or
                        metrics["predictions_sha256"] != sha(prediction_path) or
                        abs(mse - metrics["test_mse"]) > 1e-9 or
                        np.max(np.abs(saved_residual - replayed_residual)) > 1e-10 or
                        abs(replayed_residual.mean() -
                            metrics["test_physical_residual_mean"]) > 1e-10 or
                        metrics["optimizer_steps_per_epoch"] != 12 or
                        metrics["test_used_for_selection"]):
                    raise ValueError(f"Checkpoint/prediction replay differs: {protocol}/{variant}/{bank_seed}/{seed}")
                replays.append({"variant": variant, "bank_seed": bank_seed,
                                "seed": seed, "mse": mse,
                                "residual": float(replayed_residual.mean()),
                                "cpu_fp64_replay_max_deviation": deviation,
                                "cpu_fp64_inference_us_per_sample": inference_us})
    return {"config": config, "report": report, "labels": labels,
            "bank_manifests": bank_rows, "replays": replays,
            "max_extra_label_residual": label_residual,
            "source_sha256": {"config": sha(config_path),
                              "dataset": sha(out / "dataset.npz"),
                              "labels": sha(labels_path),
                              "report": sha(report_path)}}


def circuit_regime_rows(root: Path, config: dict) -> list[dict]:
    out = root / "rebuttal_runs" / config["protocol_id"]
    with np.load(out / "dataset.npz", allow_pickle=False) as saved:
        q_test = saved["q_test"]
        y_test = ((saved["z_test"] - saved["z_mean"]) /
                  saved["z_scale"]).astype(np.float32)
    group = np.argmax(np.abs(q_test[:, 8:]), axis=1)
    rows = []
    for regime in range(4):
        mask = group == regime
        if mask.sum() < 50:
            raise ValueError("Insufficient circuit test cases in a conductance regime")
        row = {"conductance_group": regime, "test_count": int(mask.sum())}
        for variant in ("pm", "geometry", "labels"):
            banks = [None] if variant == "pm" else config["bank_seeds"]
            bank_mse, bank_residual = [], []
            for bank_seed in banks:
                seed_mse, seed_residual = [], []
                for seed in config["train_seeds"]:
                    path = out / "runs" / variant
                    if bank_seed is not None:
                        path /= str(bank_seed)
                    path = path / str(seed) / "predictions_test.npz"
                    with np.load(path, allow_pickle=False) as saved:
                        seed_mse.append(float(np.mean((saved["prediction_std"][mask] -
                                                       y_test[mask]) ** 2)))
                        seed_residual.append(float(saved["physical_residual"][mask].mean()))
                bank_mse.append(statistics.mean(seed_mse))
                bank_residual.append(statistics.mean(seed_residual))
            row[f"{variant}_mse"] = statistics.mean(bank_mse)
            row[f"{variant}_residual"] = statistics.mean(bank_residual)
        rows.append(row)
    return rows


def build(root: Path, source_root: Path, output: Path, audit_path: Path) -> dict:
    systems = {stem: audit_system(root, source_root, stem, protocol)
               for stem, protocol in SPECS}
    circuit = systems["abok_nonlinear_resistor_extension_v1"]
    regimes = circuit_regime_rows(root, circuit["config"])
    source_table = root / "outputs/ABOK_Q2_Q3_EXPANDED_TABLES_V1.md"
    lines = ["# ABok domain-extension evidence: Q2 and Q3", "",
             "This supplement adds an existing shallow-water free-surface solver from the",
             "project resources and a newly specified nonlinear resistor network. The latter",
             "varies four conductance groups as input controls, alongside eight current inputs.",
             "Neither is part of submitted Table 3 or Appendix H. All three center banks and",
             "all three training seeds were retained; checkpoint selection used validation MSE.",
             "", "## Q2: independent centers and end-to-end prediction", "",
             "Each system uses 96 train-only centers per bank, four scales, eight response",
             "directions, eight allocation directions and eight Hutchinson probes. Results",
             "are mean±sample SD over three training seeds within each bank. PM is the",
             "seed-matched backbone; the active adapter uses physical P/rho/pi.", "",
             "| System | Bank | Centers/rank | P overlap | rho RMSE | pi RMSE | PM MSE | Geometry MSE | MSE gain (%) | PM residual | Geometry residual | Residual gain (%) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {"shallow_water_2d": "Shallow water", "nonlinear_resistor_4x4": "Resistor network"}
    for item in systems.values():
        for row in item["report"]["banks"]:
            lines.append("| " + " | ".join((
                labels[row["system"]], str(row["bank_seed"]),
                f"{row['center_count']}/{row['rank']}",
                f"{row['projector_overlap']:.3f}", f"{row['rho_rmse']:.4f}",
                f"{row['pi_rmse']:.4f}",
                f"{row['pm_test_mse_mean']:.6g}±{row['pm_test_mse_sd']:.3g}",
                f"{row['geometry_test_mse_mean']:.6g}±{row['geometry_test_mse_sd']:.3g}",
                f"{row['geometry_mse_gain_pct']:.2f}",
                f"{row['pm_test_physical_residual_mean_mean']:.6g}±{row['pm_test_physical_residual_mean_sd']:.3g}",
                f"{row['geometry_test_physical_residual_mean_mean']:.6g}±{row['geometry_test_physical_residual_mean_sd']:.3g}",
                f"{row['geometry_residual_gain_pct']:.2f}",
            )) + " |")
    lines.extend(["", "The full three-system Q2 bank table remains in",
                  f"`{source_table.relative_to(root)}`. These new domains use a smaller",
                  "96-center geometry budget and a 100-epoch adapter cap, so their magnitudes",
                  "must not be pooled with the original three-system cohorts.", "",
                  "## Q3: measured construction time versus extra labels", "",
                  "The extra-label count was fixed from a pilot before model testing. Each",
                  "label-arm epoch samples half its supervised updates from original labels",
                  "and half from the extra pool; both arms use 12 updates per epoch.",
                  "G/L means geometry/extra-label model. MSE and residual below are the mean",
                  "of three bank means; ± is the sample SD *between banks*.", "",
                  "| System | Geometry centers | Geometry s | Original labels: N/s | Extra labels: N/s | Stage G/L s | CPU inference G/L us/sample | MSE G/L | Residual G/L |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for item in systems.values():
        rows = item["report"]["banks"]
        config = item["config"]
        manifest = json.loads((root / "rebuttal_runs" / config["protocol_id"] /
                               "dataset_manifest.json").read_text())
        geometry_time = [row["construction_sec"] for row in rows]
        g_train = [row["geometry_training_sec_mean"] for row in rows]
        l_train = [row["labels_training_sec_mean"] for row in rows]
        g_mse = [row["geometry_test_mse_mean"] for row in rows]
        l_mse = [row["labels_test_mse_mean"] for row in rows]
        g_res = [row["geometry_test_physical_residual_mean_mean"] for row in rows]
        l_res = [row["labels_test_physical_residual_mean_mean"] for row in rows]
        label_time = item["labels"]["label_generation_sec"]
        stage_g = [a + b for a, b in zip(geometry_time, g_train, strict=True)]
        stage_l = [label_time + t for t in l_train]
        inference_g = [row["cpu_fp64_inference_us_per_sample"] for row in item["replays"]
                       if row["variant"] == "geometry"]
        inference_l = [row["cpu_fp64_inference_us_per_sample"] for row in item["replays"]
                       if row["variant"] == "labels"]
        lines.append("| " + " | ".join((
            labels[config["system_name"]], str(config["centers_per_bank"]),
            mean_sd(geometry_time, 4),
            f"{config['train_count']}/{manifest['generation_sec']['train']:.3f}",
            f"{item['labels']['label_count']}/{label_time:.3f}",
            f"{statistics.mean(stage_g):.2f}/{statistics.mean(stage_l):.2f}",
            f"{statistics.mean(inference_g):.2f}/{statistics.mean(inference_l):.2f}",
            f"{mean_sd(g_mse)}/{mean_sd(l_mse)}",
            f"{mean_sd(g_res)}/{mean_sd(l_res)}",
        )) + " |")
    lines.extend(["", "Inference timing uses model-only CPU FP64, one thread, batch 256, three",
                  "warmups and ten timed rounds over the same 512 test inputs, with no solver.",
                  "The new-system geometry builds each use 3,840 response evaluations,",
                  "7,680 endpoint state solves/JVP factorizations and 61,440 Hutchinson",
                  "right-hand-side actions per bank. These operations are not counted as",
                  "equivalent to a label solve. On both new systems extra labels outperform",
                  "geometry at near-equal generation time; the geometry adapter still",
                  "improves over PM under independent center resampling. This identifies",
                  "a cost boundary where labels are inexpensive. Original three-system",
                  "wall-time and equal-nominal-call results remain reported separately.", "",
                  "## Circuit conductance regimes", "",
                  "The circuit test split contains four observed regimes classified by the",
                  "conductance group with the largest absolute log change. Values are MSE",
                  "averaged over all three center-bank means for G/L, and over three PM seeds.", "",
                  "| Dominant conductance group | Test samples | PM MSE | Geometry MSE | Extra-label MSE |",
                  "|---:|---:|---:|---:|---:|"])
    for row in regimes:
        lines.append("| " + " | ".join((str(row["conductance_group"]),
            str(row["test_count"]), f"{row['pm_mse']:.6g}",
            f"{row['geometry_mse']:.6g}", f"{row['labels_mse']:.6g}")) + " |")
    lines.extend(["", "The circuit is a new, specified equilibrium model with varying",
                  "conductances; the held-out samples come from the same mixture of",
                  "conductance regimes as training. This does not establish generalization",
                  "to an unseen topology or a new boundary condition. Original Appendix J",
                  "certification remains separate from these supplementary runs.", "",
                  "## Provenance", ""])
    for stem, item in systems.items():
        lines.append(f"- `{stem}` dataset `{item['source_sha256']['dataset']}`; "
                     f"labels `{item['source_sha256']['labels']}`; "
                     f"audit `{item['source_sha256']['report']}`.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    audit = {"status": "PASS_TWO_SUPPLEMENTARY_SYSTEMS_THREE_BANKS_THREE_SEEDS",
             "systems": {stem: {"max_extra_label_residual": item["max_extra_label_residual"],
                               "bank_count": len(item["bank_manifests"]),
                               "checkpoint_replays": len(item["replays"]),
                               "geometry_inference_us_mean": statistics.mean(
                                   row["cpu_fp64_inference_us_per_sample"]
                                   for row in item["replays"] if row["variant"] == "geometry"),
                               "labels_inference_us_mean": statistics.mean(
                                   row["cpu_fp64_inference_us_per_sample"]
                                   for row in item["replays"] if row["variant"] == "labels"),
                               "max_cpu_fp64_replay_deviation": max(
                                   row["cpu_fp64_replay_max_deviation"] for row in item["replays"]),
                               "source_sha256": item["source_sha256"]}
                         for stem, item in systems.items()},
             "circuit_regimes": regimes, "output_sha256": sha(output),
             "code_sha256": sha(Path(__file__)), "test_used_for_selection": False}
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    result = build(*(p.resolve() for p in
                     (args.root, args.source_root, args.out, args.audit)))
    print(json.dumps({"status": result["status"],
                      "systems": result["systems"]}, indent=2))


if __name__ == "__main__":
    main()
