"""Replay all matched active-path Heat attribution checkpoints and contrasts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from ganar.data.geometry import GeometryBanks, build_geometry_banks
from ganar.nrgd.build_geometry import _allocation_chunk
import rebuttal.verify_abok_q2_heat_paperfaithful_layerwise as replay


SYSTEM = "nonlinear_heat_fem"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(workspace: Path, config_path: Path, runs: Path, output: Path,
        table: Path) -> dict:
    workspace, config_path, runs, output, table = (path.resolve() for path in
                                                 (workspace, config_path, runs, output, table))
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    config = json.loads(config_path.read_text())
    launch_path = runs / "summary.json"
    targets_path = root / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1/summary.json"
    launch = json.loads(launch_path.read_text())
    targets = json.loads(targets_path.read_text())
    expected = {(bank, variant, seed) for bank in config["bank_seeds"]
                for variant in config["variants"] for seed in config["train_seeds"]}
    if (launch["status"] != "COMPLETE" or launch["jobs"] != 27 or launch["failures"] or
            {(row["bank_seed"], row["variant"], row["train_seed"])
             for row in launch["results"]} != expected or
            launch["source_sha256"]["config"] != sha(config_path) or
            launch["source_sha256"]["targets"] != sha(targets_path) or
            targets["status"] != "ABOK_Q2_ATTRIBUTION_TARGETS_COMPLETE" or
            targets["source_sha256"]["config"] != sha(config_path) or
            config["test_used_for_selection"]):
        raise ValueError("Heat attribution matrix incomplete")
    release = workspace / config["source_release"]
    dataset_path = release / "data_store/processed" / SYSTEM / "dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        z, q_scale, z_scale = data["z"], data["q_scale"], data["z_scale"]
    rows = []
    source = {"config": sha(config_path), "launcher": sha(launch_path),
              "targets": sha(targets_path), "dataset": sha(dataset_path),
              "code": sha(Path(__file__))}
    for bank in config["bank_seeds"]:
        bank_targets = {}
        for variant in config["variants"]:
            path = (root / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1" /
                    str(bank) / variant / "targets.npz")
            with np.load(path, allow_pickle=False) as data:
                bank_targets[variant] = {key: data[key] for key in data.files}
            source[f"target/{bank}/{variant}"] = sha(path)
        true = bank_targets["physics_true"]
        uniform = bank_targets["allocation_uniform"]
        random = bank_targets["projector_random"]
        rank = int(round(float(np.trace(true["projector"]))))
        if (not np.array_equal(true["center_indices"], uniform["center_indices"]) or
                not np.array_equal(true["center_indices"], random["center_indices"]) or
                not np.array_equal(true["projector"], uniform["projector"]) or
                not np.array_equal(true["rho"], uniform["rho"]) or
                not np.array_equal(true["rho"], random["rho"]) or
                not np.allclose(uniform["pi"], .5, rtol=0, atol=0) or
                int(round(float(np.trace(random["projector"])))) != rank or
                np.allclose(random["projector"], true["projector"]) or
                not np.allclose(random["pi"].sum(1), 1, atol=1e-12)):
            raise ValueError(f"Attribution target contract differs: bank {bank}")
        generated = build_geometry_banks(len(true["center_indices"]), q_scale.shape[0],
                                         namespace=f"E04_R_{SYSTEM}_{bank}")
        subset = GeometryBanks(generated.directions[:1], generated.hutchinson[:1],
                               generated.dominant_latent[:1], generated.complement_latent[:1])
        idx = int(true["center_indices"][0])
        spot, valid, _ = _allocation_chunk((SYSTEM, true["centers"][:1], z[idx:idx + 1],
                                             q_scale, z_scale, random["projector"],
                                             config["allocation_scale"], subset))
        spot_pi = spot[0] / spot[0].sum()
        if not valid.all() or not np.allclose(spot_pi, random["pi"][0], rtol=0, atol=1e-10):
            raise ValueError(f"Random-projector pi physical spot replay failed: {bank}")
        for variant in config["variants"]:
            job_config = runs / "configs" / str(bank) / f"{variant}.json"
            run_dir = runs / "runs" / str(bank) / variant
            replay.EXPERIMENT = json.loads(job_config.read_text())["protocol_id"]
            audit_path = runs / "replays" / str(bank) / f"{variant}.json"
            detail_table = runs / "replays" / str(bank) / f"{variant}.csv"
            result = replay.verify(workspace, job_config, run_dir, audit_path, detail_table)
            if result["jobs"] != 3 or result["test_used_for_selection"]:
                raise ValueError(f"Model replay differs: {bank}/{variant}")
            source[f"replay/{bank}/{variant}"] = sha(audit_path)
            for member in result["rows"]:
                metrics_path = run_dir / str(member["seed"]) / "metrics.json"
                metrics = json.loads(metrics_path.read_text())
                rows.append({"bank_seed": bank, "variant": variant,
                             "train_seed": member["seed"],
                             "mse_std": member["mse_std"],
                             "physical_residual_mean": member["physical_residual_mean"],
                             "pm_mse_std": member["pm_mse_std"],
                             "pm_residual_mean": member["pm_physical_residual_mean"],
                             "trainable_parameters": metrics["active_layerwise_parameters"],
                             "best_epoch": member["best_epoch"],
                             "checkpoint_sha256": member["checkpoint_sha256"],
                             "target_sha256": metrics["target_sha256"]})
    paired = []
    for bank in config["bank_seeds"]:
        for seed in config["train_seeds"]:
            pair = {row["variant"]: row for row in rows
                    if row["bank_seed"] == bank and row["train_seed"] == seed}
            if len(pair) != 3 or len({row["trainable_parameters"] for row in pair.values()}) != 1:
                raise ValueError(f"Active model capacity mismatch: {bank}/{seed}")
            for control in ("projector_random", "allocation_uniform"):
                paired.append({"bank_seed": bank, "train_seed": seed,
                               "control": control,
                               "true_minus_control_mse": pair["physics_true"]["mse_std"] - pair[control]["mse_std"],
                               "true_minus_control_residual": pair["physics_true"]["physical_residual_mean"] - pair[control]["physical_residual_mean"]})
    by_variant = []
    for variant in config["variants"]:
        group = [row for row in rows if row["variant"] == variant]
        by_variant.append({"variant": variant,
                           "mse_mean": statistics.mean(row["mse_std"] for row in group),
                           "residual_mean": statistics.mean(row["physical_residual_mean"] for row in group),
                           "mse_wins_vs_pm": sum(row["mse_std"] < row["pm_mse_std"] for row in group),
                           "residual_wins_vs_pm": sum(row["physical_residual_mean"] < row["pm_residual_mean"] for row in group)})
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    source["table"] = sha(table)
    report = {"status": "PASS_27_MATCHED_ACTIVE_HEAT_ATTRIBUTION_REPLAYS_EXPLORATORY",
              "rows": rows, "paired": paired, "by_variant": by_variant,
              "true_mse_wins_vs_random": sum(row["true_minus_control_mse"] < 0 for row in paired if row["control"] == "projector_random"),
              "true_mse_wins_vs_uniform": sum(row["true_minus_control_mse"] < 0 for row in paired if row["control"] == "allocation_uniform"),
              "test_used_for_selection": False,
              "original_appendix_j_certified": False,
              "source_sha256": source,
              "claim_boundary": "Matched active-path controls across all Heat banks/seeds. Random projector allocation is recomputed physically; uniform control retains the pi head. Results are exploratory because original Appendix J is unresolved."}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    report = run(args.workspace, args.config, args.runs, args.out, args.table)
    print(json.dumps({"status": report["status"], "by_variant": report["by_variant"],
                      "true_mse_wins_vs_random": report["true_mse_wins_vs_random"],
                      "true_mse_wins_vs_uniform": report["true_mse_wins_vs_uniform"]}, indent=2))


if __name__ == "__main__":
    main()
