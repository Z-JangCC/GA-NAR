"""Audit expanded train-only rho/pi probes across original center banks."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

from rebuttal.run_abok_q2_shared_probe_descriptor import TARGETS, sha


PROTOCOL = "ABOK_Q2_SHARED_PROBE_DESCRIPTOR_64_V2"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def run(workspace: Path, root: Path, config_path: Path,
        output: Path, report: Path) -> dict:
    workspace, root, config_path, output, report = (
        path.resolve() for path in (workspace, root, config_path, output, report))
    config = read(config_path)
    if (config["protocol_id"] != PROTOCOL or
            config["systems"] != list(TARGETS) or
            config["bank_seeds"] != [101, 202, 303] or
            config["probe_count"] != 64 or config["test_used_for_selection"]):
        raise ValueError("Expanded probe protocol differs")
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    rows, sources = [], {"config": sha(config_path), "code": sha(Path(__file__))}
    for system in config["systems"]:
        folder = root / "rebuttal_runs" / PROTOCOL / system
        summary_path, probes_path = folder / "summary.json", folder / "probes.npz"
        summary = read(summary_path)
        dataset_path = release / "data_store/processed" / system / "dataset.npz"
        with np.load(dataset_path, allow_pickle=False) as dataset, np.load(
                probes_path, allow_pickle=False) as probes:
            indices = probes["indices"].astype(int)
            train, val, test = (dataset[key].astype(int) for key in
                                ("train", "val", "test"))
            if (len(indices) != 64 or len(np.unique(indices)) != 64 or
                    not np.isin(indices, train).all() or
                    np.intersect1d(indices, val).size or
                    np.intersect1d(indices, test).size or
                    summary["probe_count"] != 64 or
                    not summary["train_only_and_disjoint_from_all_centers"] or
                    summary["config_sha256"] != sha(config_path) or
                    summary["source_sha256"]["common_probe_arrays"] != sha(probes_path) or
                    summary["probe_index_sha256"] !=
                    hashlib.sha256(indices.tobytes()).hexdigest()):
                raise ValueError(f"Expanded probe split/source differs: {system}")
            for bank in config["bank_seeds"]:
                target_path = root / "rebuttal_runs" / TARGETS[system] / str(bank) / "targets.npz"
                with np.load(target_path, allow_pickle=False) as target:
                    centers = target["center_indices"].astype(int)
                    if np.intersect1d(indices, centers).size:
                        raise ValueError(f"Expanded probe overlaps center: {system}/{bank}")
                sources[f"targets/{system}/{bank}"] = sha(target_path)
            rho = {bank: probes[f"rho_{bank}"] for bank in config["bank_seeds"]}
            pi = {bank: probes[f"pi_{bank}"] for bank in config["bank_seeds"]}
            for field, values in (("rho", rho), ("pi", pi)):
                if any(not np.isfinite(value).all() for value in values.values()):
                    raise ValueError(f"Expanded {field} values are nonfinite")
            # Denominator: RMS of within-bank, across-input centered descriptors.
            rho_scale = float(np.sqrt(np.mean([
                np.mean((values - values.mean(axis=0)) ** 2)
                for values in rho.values()])))
            pi_scale = float(np.sqrt(np.mean([
                np.mean((values - values.mean(axis=0)) ** 2)
                for values in pi.values()])))
            if rho_scale <= 0 or pi_scale <= 0:
                raise ValueError(f"Expanded descriptor variation vanishes: {system}")
            pair_rows = []
            for pair in summary["pairs"]:
                left, right = pair["bank_a"], pair["bank_b"]
                rho_rmse = float(np.sqrt(np.mean((rho[left] - rho[right]) ** 2)))
                pi_rmse = float(np.sqrt(np.mean((pi[left] - pi[right]) ** 2)))
                if (abs(rho_rmse - pair["rho_rmse_common_probe"]) > 1e-12 or
                        abs(pi_rmse - pair["pi_rmse_common_probe"]) > 1e-12):
                    raise ValueError(f"Expanded pair metrics differ: {system}/{left}/{right}")
                pair_rows.append({"bank_a": left, "bank_b": right,
                                  "rho_rmse": rho_rmse,
                                  "rho_rmse_over_within_bank_sd": rho_rmse / rho_scale,
                                  "pi_rmse": pi_rmse,
                                  "pi_rmse_over_within_bank_sd": pi_rmse / pi_scale})
            if len(pair_rows) != 3:
                raise ValueError(f"Expanded pair set incomplete: {system}")
            rows.append({"system": system, "probe_count": 64,
                         "rho_within_bank_sd_rms": rho_scale,
                         "pi_within_bank_sd_rms": pi_scale,
                         "rho_rmse_mean": statistics.mean(row["rho_rmse"] for row in pair_rows),
                         "rho_normalized_rmse_mean": statistics.mean(
                             row["rho_rmse_over_within_bank_sd"] for row in pair_rows),
                         "pi_rmse_mean": statistics.mean(row["pi_rmse"] for row in pair_rows),
                         "pi_normalized_rmse_mean": statistics.mean(
                             row["pi_rmse_over_within_bank_sd"] for row in pair_rows),
                         "pairs": pair_rows,
                         "probe_indices_sha256": summary["probe_index_sha256"]})
        sources[f"summary/{system}"] = sha(summary_path)
        sources[f"probes/{system}"] = sha(probes_path)
        sources[f"dataset/{system}"] = sha(dataset_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# ABok Q2: 64 Common Train-Side Descriptor Probes", "",
             "The three original systems use 64 common inputs sampled from",
             "training data outside all three geometry-center banks. The",
             "inputs are disjoint from validation and test indices. No model",
             "training or test-time Jacobian access is used. Pairwise rho/pi",
             "RMSE is divided by the RMS across-input SD within the three",
             "banks; this shows whether bank disagreement is large relative",
             "to the descriptors' own variation across operating inputs.", "",
             "| System | Rho RMSE | Rho normalized RMSE | Pi RMSE | Pi normalized RMSE |",
             "|---|---:|---:|---:|---:|"]
    for row in rows:
        lines.append("| " + " | ".join((row["system"],
            f"{row['rho_rmse_mean']:.6f}",
            f"{row['rho_normalized_rmse_mean']:.3f}",
            f"{row['pi_rmse_mean']:.6f}",
            f"{row['pi_normalized_rmse_mean']:.3f}")) + " |")
    lines.extend(["", "All three bank-pair values, probe-index hashes and",
                  "source-checkpoint hashes are stored in the JSON audit.", ""])
    report.write_text("\n".join(lines))
    result = {"status": "PASS_ABOK_Q2_EXPANDED_COMMON_TRAIN_PROBES",
              "systems": rows, "test_used_for_selection": False,
              "source_sha256": {**sources, "report": sha(report)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.workspace, args.root, args.config, args.out, args.report)
    print(json.dumps({"status": result["status"], "systems": len(result["systems"])}))


if __name__ == "__main__":
    main()
