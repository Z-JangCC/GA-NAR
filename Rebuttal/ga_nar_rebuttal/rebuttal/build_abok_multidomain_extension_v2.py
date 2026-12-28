"""Audit and summarize three prespecified additional ABok physical systems."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from rebuttal.build_abok_extended_domain_evidence import audit_system, mean_sd


SPECS = (
    ("abok_allen_cahn_extension_v1", "ABOK_ALLEN_CAHN_EXTENSION_V1", "Allen-Cahn"),
    ("abok_reaction_transport_extension_v1", "ABOK_REACTION_TRANSPORT_EXTENSION_V1",
     "Reaction transport"),
    ("abok_hydraulic_pipe_extension_v1", "ABOK_HYDRAULIC_PIPE_EXTENSION_V1",
     "Hydraulic network"),
)
STATE_DIMENSIONS = {"Allen-Cahn": 64, "Reaction transport": 25,
                    "Hydraulic network": 64}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def regime_rows(root: Path, config: dict) -> list[dict]:
    if config["system_name"] == "allen_cahn_2d":
        return []
    out = root / "rebuttal_runs" / config["protocol_id"]
    with np.load(out / "dataset.npz", allow_pickle=False) as data:
        q_test = data["q_test"]
        y_test = ((data["z_test"] - data["z_mean"]) / data["z_scale"]).astype(np.float32)
    group = np.argmax(np.abs(q_test[:, -4:]), axis=1)
    rows = []
    for regime in range(4):
        mask = group == regime
        if mask.sum() < 50:
            raise ValueError(f"Insufficient test samples for group {regime}")
        row = {"dominant_parameter_group": regime, "test_count": int(mask.sum())}
        for variant in ("pm", "geometry", "labels"):
            bank_means = []
            for bank in ([None] if variant == "pm" else config["bank_seeds"]):
                seed_values = []
                for seed in config["train_seeds"]:
                    path = out / "runs" / variant
                    if bank is not None:
                        path /= str(bank)
                    with np.load(path / str(seed) / "predictions_test.npz",
                                 allow_pickle=False) as prediction:
                        seed_values.append(float(np.mean(
                            (prediction["prediction_std"][mask] - y_test[mask]) ** 2)))
                bank_means.append(statistics.mean(seed_values))
            row[f"{variant}_mse"] = statistics.mean(bank_means)
        rows.append(row)
    return rows


def run_hashes(root: Path, config: dict) -> dict[str, str]:
    out = root / "rebuttal_runs" / config["protocol_id"] / "runs"
    hashes = {}
    for variant in ("pm", "geometry", "labels"):
        for bank in ([None] if variant == "pm" else config["bank_seeds"]):
            for seed in config["train_seeds"]:
                folder = out / variant
                if bank is not None:
                    folder /= str(bank)
                folder /= str(seed)
                for name in ("metrics.json", "checkpoint.pt", "predictions_test.npz"):
                    path = folder / name
                    hashes[str(path.relative_to(root))] = sha(path)
    return hashes


def build(root: Path, source_root: Path, output: Path, audit_path: Path) -> dict:
    systems = [(label, audit_system(root, source_root, stem, protocol))
               for stem, protocol, label in SPECS]
    regimes = {label: regime_rows(root, item["config"]) for label, item in systems}
    lines = ["# ABok multi-domain extension V2", "",
             "Three systems were specified before reading their test results: an existing",
             "8x8 Allen-Cahn phase-field equilibrium, a new 5x5 reaction-transport network",
             "with regional kinetics, and a new 8x8 hydraulic pipe network with variable",
             "conductances. The corresponding output dimensions are 64, 25 and 64; input",
             "dimensions are 64, 12 and 16. They extend the previously audited resistor",
             "network (16 outputs) and shallow-water equilibrium (64 outputs). All systems",
             "are explicit, stylized implicit-equation benchmarks rather than field datasets.",
             "", "## Q2: center resampling", "",
             "Each system fixes one supervised split and uses independent train-only center",
             "banks 101/202/303, 96 centers per bank, four scales and 8/8/8 response/",
             "allocation/probe counts. Each bank pairs three training seeds. PM denotes the",
             "seed-matched backbone. Outcome values are mean±sample SD across training seeds",
             "inside a bank; projector/descriptor values compare that bank to its two peers",
             "on the same 16 train-only probe inputs.", "",
             "| System | Bank | Centers/rank | P overlap | rho/pi RMSE | PM MSE | Geometry MSE | MSE gain (%) | PM residual | Geometry residual | Residual gain (%) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, item in systems:
        for row in item["report"]["banks"]:
            lines.append("| " + " | ".join((
                label, str(row["bank_seed"]), f"{row['center_count']}/{row['rank']}",
                f"{row['projector_overlap']:.3f}",
                f"{row['rho_rmse']:.4f}/{row['pi_rmse']:.4f}",
                f"{row['pm_test_mse_mean']:.6g}±{row['pm_test_mse_sd']:.3g}",
                f"{row['geometry_test_mse_mean']:.6g}±{row['geometry_test_mse_sd']:.3g}",
                f"{row['geometry_mse_gain_pct']:.2f}",
                f"{row['pm_test_physical_residual_mean_mean']:.6g}±{row['pm_test_physical_residual_mean_sd']:.3g}",
                f"{row['geometry_test_physical_residual_mean_mean']:.6g}±{row['geometry_test_physical_residual_mean_sd']:.3g}",
                f"{row['geometry_residual_gain_pct']:.2f}",
            )) + " |")
    lines.extend(["", "Bank is the outer resampling unit. These are supplemental active",
                  "100-epoch adapters and do not replace submitted Full checkpoints or",
                  "certify the original Appendix J gate.", "",
                  "## Q3: original construction budget versus extra labels", "",
                  "The extra-label pool size was fixed from a solver-time pilot before model",
                  "testing. The geometry and extra-label models use the same adapter",
                  "architecture and 12 optimizer updates per epoch; the latter draws half",
                  "from the original and half from the extra pool. Inference uses model-only",
                  "CPU FP64, one thread, batch 256, three warmups and ten timed rounds.",
                  "Outcome means±sample SD below are across three bank means.", "",
                  "| System | Geometry s | Base labels N/s | Extra labels N/s | PM train s | Stage G/L s | Inference G/L us/sample | MSE G/L | Residual G/L |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    summary_rows = []
    for label, item in systems:
        config, rows = item["config"], item["report"]["banks"]
        out = root / "rebuttal_runs" / config["protocol_id"]
        dataset = json.loads((out / "dataset_manifest.json").read_text())
        label_budget = item["labels"]
        geometry_sec = [row["construction_sec"] for row in rows]
        g_stage = [row["construction_sec"] + row["geometry_training_sec_mean"]
                   for row in rows]
        l_stage = [label_budget["label_generation_sec"] +
                   row["labels_training_sec_mean"] for row in rows]
        g_mse = [row["geometry_test_mse_mean"] for row in rows]
        l_mse = [row["labels_test_mse_mean"] for row in rows]
        g_residual = [row["geometry_test_physical_residual_mean_mean"] for row in rows]
        l_residual = [row["labels_test_physical_residual_mean_mean"] for row in rows]
        g_infer = [r["cpu_fp64_inference_us_per_sample"] for r in item["replays"]
                   if r["variant"] == "geometry"]
        l_infer = [r["cpu_fp64_inference_us_per_sample"] for r in item["replays"]
                   if r["variant"] == "labels"]
        lines.append("| " + " | ".join((
            label, mean_sd(geometry_sec, 4),
            f"{config['train_count']}/{dataset['generation_sec']['train']:.3f}",
            f"{label_budget['label_count']}/{label_budget['label_generation_sec']:.3f}",
            f"{rows[0]['pm_training_sec_mean']:.2f}",
            f"{statistics.mean(g_stage):.2f}/{statistics.mean(l_stage):.2f}",
            f"{statistics.mean(g_infer):.2f}/{statistics.mean(l_infer):.2f}",
            f"{mean_sd(g_mse)}/{mean_sd(l_mse)}",
            f"{mean_sd(g_residual)}/{mean_sd(l_residual)}",
        )) + " |")
        summary_rows.append({
            "system": label, "state_dimension": STATE_DIMENSIONS[label],
            "geometry_construction_sec_mean": statistics.mean(geometry_sec),
            "geometry_construction_sec_sample_sd": statistics.stdev(geometry_sec),
            "base_label_generation_sec": dataset["generation_sec"]["train"],
            "extra_label_count": label_budget["label_count"],
            "extra_label_generation_sec": label_budget["label_generation_sec"],
            "pm_training_sec_mean": rows[0]["pm_training_sec_mean"],
            "geometry_incremental_training_sec_mean": statistics.mean(
                row["geometry_training_sec_mean"] for row in rows),
            "labels_incremental_training_sec_mean": statistics.mean(
                row["labels_training_sec_mean"] for row in rows),
            "geometry_stage_sec_mean": statistics.mean(g_stage),
            "labels_stage_sec_mean": statistics.mean(l_stage),
            "geometry_inference_us_per_sample_mean": statistics.mean(g_infer),
            "labels_inference_us_per_sample_mean": statistics.mean(l_infer),
            "pm_mse_mean": rows[0]["pm_test_mse_mean"],
            "geometry_mse_mean": statistics.mean(g_mse),
            "labels_mse_mean": statistics.mean(l_mse),
            "pm_residual_mean": rows[0]["pm_test_physical_residual_mean_mean"],
            "geometry_residual_mean": statistics.mean(g_residual),
            "labels_residual_mean": statistics.mean(l_residual),
            "geometry_bank_mse_gains": [row["geometry_mse_gain_pct"] for row in rows],
            "geometry_bank_residual_gains": [row["geometry_residual_gain_pct"] for row in rows],
        })
    lines.extend(["", "Each geometry build uses 3,840 finite-scale response evaluations,",
                  "7,680 endpoint state solves/JVP factorizations and 61,440 Hutchinson",
                  "right-hand-side actions. Same wall time is not the same physics-operation",
                  "budget. The original three-system cost cohort uses a different legacy",
                  "correction and must not be pooled with these active adapters.", "",
                  "## Configuration-group results", "",
                  "Reaction kinetics and hydraulic pipe conductances each vary in four",
                  "observed input groups. Groups are identified by the largest absolute",
                  "log-parameter change in the unchanged test split. Test samples come from",
                  "the same four-group mixture as training; unseen groups/topologies are",
                  "not established.", "",
                  "| System | Group | Test count | PM MSE | Geometry MSE | Extra-label MSE |",
                  "|---|---:|---:|---:|---:|---:|"])
    for label, rows in regimes.items():
        for row in rows:
            lines.append("| " + " | ".join((label,
                str(row["dominant_parameter_group"]), str(row["test_count"]),
                f"{row['pm_mse']:.6g}", f"{row['geometry_mse']:.6g}",
                f"{row['labels_mse']:.6g}")) + " |")
    lines.extend(["", "## Provenance", ""])
    for label, item in systems:
        hashes = item["source_sha256"]
        lines.append(f"- {label}: dataset `{hashes['dataset']}`, "
                     f"extra labels `{hashes['labels']}`, summary `{hashes['report']}`.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    system_code = {
        "Reaction transport": root / "rebuttal/systems/reaction_transport.py",
        "Hydraulic network": root / "rebuttal/systems/hydraulic_network.py",
        "Allen-Cahn": source_root / "src/implicit_surrogate/systems/field_equilibria.py",
    }
    audit = {"status": "PASS_THREE_MULTIDOMAIN_SYSTEMS_ALL_BANKS_AND_SEEDS_AUDITED",
             "systems": summary_rows, "configuration_groups": regimes,
             "all_new_system_bank_mse_gains": all(all(gain > 0 for gain in row["geometry_bank_mse_gains"])
                                                   for row in summary_rows),
             "all_new_system_bank_residual_gains": all(all(gain > 0 for gain in row["geometry_bank_residual_gains"])
                                                        for row in summary_rows),
             "checkpoint_replays": {label: len(item["replays"]) for label, item in systems},
             "source_sha256": {label: item["source_sha256"] for label, item in systems},
             "system_code_sha256": {label: sha(path) for label, path in system_code.items()},
             "run_artifact_sha256": {label: run_hashes(root, item["config"])
                                     for label, item in systems},
             "output_sha256": sha(output), "code_sha256": sha(Path(__file__)),
             "test_used_for_selection": False, "original_appendix_j_certified": False}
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
    result = build(*(path.resolve() for path in
                     (args.root, args.source_root, args.out, args.audit)))
    print(json.dumps({"status": result["status"],
                      "systems": result["systems"]}, indent=2))


if __name__ == "__main__":
    main()
