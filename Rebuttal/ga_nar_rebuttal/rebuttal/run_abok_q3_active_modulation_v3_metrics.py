"""Measure V3 final-model response along physical P_R and complement."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_abok_q3_efficiency_frontier import STEMS
from rebuttal.run_abok_shallow_water_extension import random_projector, source_system


PROTOCOL = "ABOK_Q3_ACTIVE_MODULATION_V3_METRICS"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(root: Path, source_root: Path, lock: dict,
            lock_path: Path, out: Path) -> list[dict]:
    manifests = []
    for system_name in lock["systems"]:
        source = (root / "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1" /
                  system_name / "24")
        config = json.loads((source / "effective_config.json").read_text())
        system = source_system(source_root, config)
        old_probe = (root / "rebuttal_runs/ABOK_PHYSICAL_CONSISTENCY_V1" /
                     system_name / "probes.npz")
        with np.load(old_probe, allow_pickle=False) as probes:
            indices = probes["jvp_test_indices"].astype(int)
            seed_directions = probes["directions_std"]
        with np.load(source / "dataset.npz", allow_pickle=False) as data:
            q, z = data["q_test"], data["z_test"]
            q_scale, z_scale = data["q_scale"], data["z_scale"]
        if (len(indices) != lock["test_inputs_per_system"] or
                seed_directions.shape[1] != lock["directions_per_input_per_branch"]):
            raise ValueError(f"Subspace probe lock differs: {system_name}")
        for bank in lock["bank_seeds"]:
            geometry_path = source / "geometry" / f"bank_{bank}.npz"
            with np.load(geometry_path, allow_pickle=False) as geometry:
                projector = geometry["projector"]
            branches = (projector, np.eye(projector.shape[0]) - projector)
            directions = np.empty((len(indices), seed_directions.shape[1], 2,
                                   q.shape[1]))
            true_jvp = np.empty((len(indices), seed_directions.shape[1], 2,
                                 z.shape[1]))
            for local, index in enumerate(indices):
                jacobian_state = system.state_jacobian(z[index], q[index])
                jacobian_parameter = system.parameter_jacobian(z[index], q[index])
                for direction_no, latent in enumerate(seed_directions[local]):
                    for branch, projection in enumerate(branches):
                        vector = projection @ latent
                        vector /= np.linalg.norm(vector)
                        directions[local, direction_no, branch] = vector
                        true_jvp[local, direction_no, branch] = (
                            np.linalg.solve(jacobian_state,
                                            -jacobian_parameter @ (q_scale * vector)) /
                            z_scale)
            folder = out / system_name / str(bank)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "physical_subspace_probes.npz"
            np.savez_compressed(path, test_indices=indices,
                                directions_std=directions, physical_jvp_std=true_jvp)
            manifest = {"system": system_name, "bank_seed": bank,
                        "test_inputs": len(indices),
                        "directions_per_branch": directions.shape[1],
                        "source_sha256": {"lock": sha(lock_path),
                                          "dataset": sha(source / "dataset.npz"),
                                          "geometry": sha(geometry_path),
                                          "prior_probes": sha(old_probe),
                                          "physical_subspace_probes": sha(path)},
                        "test_used_for_selection": False}
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            manifests.append(manifest)
    (out / "prepare_summary.json").write_text(json.dumps({
        "status": "PASS_FIVE_SYSTEM_PHYSICAL_SUBSPACE_PROBES",
        "banks": manifests, "test_used_for_selection": False,
    }, indent=2) + "\n")
    return manifests


def evaluate_one(root: Path, lock: dict, out: Path, system_name: str,
                 bank: int, variant: str, seed: int) -> dict:
    torch.set_num_threads(1)
    source = (root / "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1" /
              system_name / "24")
    trained = root / "rebuttal_runs" / lock["model_protocol"] / system_name
    config = json.loads((trained / "effective_config.json").read_text())
    if config["learnable_layer_scale"] or config["protocol_id"] != lock["model_protocol"]:
        raise ValueError(f"V3 model config differs: {system_name}")
    with np.load(source / "dataset.npz", allow_pickle=False) as data:
        q = data["q_test"]
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        output_dim = data["z_test"].shape[1]
    with np.load(source / "geometry" / f"bank_{bank}.npz",
                 allow_pickle=False) as geometry:
        true_projector = geometry["projector"]
        rank = int(geometry["rank"])
    projector = (true_projector if variant == "geometry" else
                 random_projector(q.shape[1], rank, 20261110 + bank))
    model = PaperFaithfulGANR(q.shape[1], output_dim, projector,
                              config["activation"],
                              hidden_dim=config["hidden_dim"],
                              ff_width=config["ff_width"], layers=config["layers"],
                              adapter_scale=config["adapter_scale"],
                              highway_seed=20261110 + seed,
                              learnable_layer_scale=False)
    folder = trained / "runs" / variant / str(bank) / str(seed)
    metrics = json.loads((folder / "metrics.json").read_text())
    checkpoint_path = folder / "checkpoint.pt"
    expected_protocol = (lock.get("labels_source_protocol", lock["model_protocol"])
                         if variant == "labels" else lock["model_protocol"])
    if (metrics["checkpoint_sha256"] != sha(checkpoint_path) or
            metrics["protocol"] != expected_protocol):
        raise ValueError(f"V3 model source differs: {folder}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "layer_scale" in checkpoint["state_dict"]:
        raise ValueError(f"V3 checkpoint unexpectedly contains layer_scale: {folder}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.float().eval()
    probe_path = out / system_name / str(bank) / "physical_subspace_probes.npz"
    with np.load(probe_path, allow_pickle=False) as probes:
        indices = probes["test_indices"].astype(int)
        directions = probes["directions_std"]
        physical = probes["physical_jvp_std"]
    x = ((q[indices] - q_mean) / q_scale).astype(np.float32)
    with torch.no_grad():
        model(torch.as_tensor(x), return_diagnostics=True)
        diagnostics = model.last_diagnostics
    modulation = statistics.mean(
        float(torch.sqrt(item["modulation"].square().mean()).item() /
              (torch.sqrt(item["base_gate"].square().mean()).item() + 1e-12))
        for item in diagnostics)
    squared_error = [[], []]
    for local, sample in enumerate(x):
        input_tensor = torch.as_tensor(sample[None, :])
        for direction_no in range(directions.shape[1]):
            for branch in range(2):
                vector = torch.as_tensor(directions[local, direction_no, branch][None, :],
                                         dtype=torch.float32)
                with torch.enable_grad():
                    _, derivative = torch.autograd.functional.jvp(
                        model, (input_tensor,), (vector,), create_graph=False,
                        strict=False)
                squared_error[branch].append((
                    derivative.detach().numpy().reshape(-1).astype(np.float64) -
                    physical[local, direction_no, branch]) ** 2)
    dominant = float(np.sqrt(np.sum(squared_error[0]) /
                             np.sum(physical[:, :, 0] ** 2)))
    complement = float(np.sqrt(np.sum(squared_error[1]) /
                               np.sum(physical[:, :, 1] ** 2)))
    return {"system": system_name, "bank_seed": bank,
            "variant": variant, "train_seed": seed,
            "dominant_relative_ift_jvp_rmse": dominant,
            "complement_relative_ift_jvp_rmse": complement,
            "layerwise_modulation_base_rms_ratio": modulation,
            "source_checkpoint_sha256": sha(checkpoint_path),
            "source_probe_sha256": sha(probe_path),
            "test_used_for_selection": False}


def evaluate(root: Path, lock: dict, lock_path: Path, out: Path,
             table: Path, report: Path) -> dict:
    preparation = json.loads((out / "prepare_summary.json").read_text())
    if (preparation["status"] != "PASS_FIVE_SYSTEM_PHYSICAL_SUBSPACE_PROBES" or
            len(preparation["banks"]) != 15):
        raise ValueError("V3 physical probe matrix incomplete")
    rows, summaries = [], []
    for system in lock["systems"]:
        for bank in lock["bank_seeds"]:
            probe_path = out / system / str(bank) / "physical_subspace_probes.npz"
            manifest = json.loads((out / system / str(bank) / "manifest.json").read_text())
            if (manifest["source_sha256"]["lock"] != sha(lock_path) or
                    manifest["source_sha256"]["physical_subspace_probes"] !=
                    sha(probe_path)):
                raise ValueError(f"V3 physical probe source changed: {system}/{bank}")
            for variant in ("geometry", "labels"):
                for seed in lock["train_seeds"]:
                    folder = out / system / str(bank) / variant / str(seed)
                    path = folder / "metrics.json"
                    if path.exists():
                        row = json.loads(path.read_text())
                        if row["source_probe_sha256"] != sha(probe_path):
                            raise ValueError(f"V3 physical result changed: {path}")
                    else:
                        row = evaluate_one(root, lock, out, system, bank, variant, seed)
                        folder.mkdir(parents=True, exist_ok=True)
                        path.write_text(json.dumps(row, indent=2) + "\n")
                    rows.append(row)
                    print(json.dumps({"system": system, "bank": bank,
                                      "variant": variant, "seed": seed,
                                      "dominant_jvp_rmse":
                                      row["dominant_relative_ift_jvp_rmse"]}),
                          flush=True)
        system_rows = [row for row in rows if row["system"] == system]
        summary = {"system": system}
        for variant in ("geometry", "labels"):
            selected = [row for row in system_rows if row["variant"] == variant]
            if len(selected) != 9:
                raise ValueError(f"V3 physics matrix incomplete: {system}/{variant}")
            for metric in ("dominant_relative_ift_jvp_rmse",
                           "complement_relative_ift_jvp_rmse",
                           "layerwise_modulation_base_rms_ratio"):
                by_bank = [statistics.mean(row[metric] for row in selected
                                           if row["bank_seed"] == bank)
                           for bank in lock["bank_seeds"]]
                summary[f"{variant}_{metric}_mean"] = statistics.mean(by_bank)
                summary[f"{variant}_{metric}_bank_sd"] = statistics.stdev(by_bank)
        for metric in ("dominant_relative_ift_jvp_rmse",
                       "complement_relative_ift_jvp_rmse"):
            summary[f"geometry_{metric}_paired_wins"] = sum(
                next(row[metric] for row in system_rows
                     if row["variant"] == "geometry" and row["bank_seed"] == bank and
                     row["train_seed"] == seed) <
                next(row[metric] for row in system_rows
                     if row["variant"] == "labels" and row["bank_seed"] == bank and
                     row["train_seed"] == seed)
                for bank in lock["bank_seeds"] for seed in lock["train_seeds"])
        summaries.append(summary)
    if len(rows) != 90:
        raise ValueError("V3 physical model matrix must have 90 rows")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [f"# ABok {lock['model_protocol']} Subspace-Resolved Final-Model Physics", "",
             "The same 24 held-out test inputs and four standardized directions",
             "per input are projected into each bank's physical P_R and its",
             "complement. The governing-equation IFT JVP and model automatic",
             "JVP are compared in standardized output coordinates. Geometry",
             "and extra-label models share fixed nonzero layer modulation.",
             "All five systems, three banks and paired train seeds are retained.",
             "Mean±sample SD is across three independent bank means.", "",
             "| System | Dominant JVP geometry±SD | Dominant JVP labels±SD | Geometry paired dominant wins | Complement JVP geometry±SD | Complement JVP labels±SD | Geometry paired complement wins | Modulation/base RMS G/L |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append("| " + " | ".join((row["system"],
            f"{row['geometry_dominant_relative_ift_jvp_rmse_mean']:.6g}±"
            f"{row['geometry_dominant_relative_ift_jvp_rmse_bank_sd']:.3g}",
            f"{row['labels_dominant_relative_ift_jvp_rmse_mean']:.6g}±"
            f"{row['labels_dominant_relative_ift_jvp_rmse_bank_sd']:.3g}",
            f"{row['geometry_dominant_relative_ift_jvp_rmse_paired_wins']}/9",
            f"{row['geometry_complement_relative_ift_jvp_rmse_mean']:.6g}±"
            f"{row['geometry_complement_relative_ift_jvp_rmse_bank_sd']:.3g}",
            f"{row['labels_complement_relative_ift_jvp_rmse_mean']:.6g}±"
            f"{row['labels_complement_relative_ift_jvp_rmse_bank_sd']:.3g}",
            f"{row['geometry_complement_relative_ift_jvp_rmse_paired_wins']}/9",
            f"{row['geometry_layerwise_modulation_base_rms_ratio_mean']:.4f}/"
            f"{row['labels_layerwise_modulation_base_rms_ratio_mean']:.4f}")) + " |")
    lines.extend(["", "These output-level physical-response metrics are",
                  "distinct from projector capture or rho/pi calibration.",
                  "A claimed majority advantage requires the complete",
                  "bank/seed matrix, not selected directions or systems.", ""])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines))
    result = {"status": "PASS_FIVE_SYSTEM_SUBSPACE_PHYSICS_REPLAY",
              "systems": summaries, "model_evaluations": len(rows),
              "geometry_dominant_jvp_better_systems": sum(
                  row["geometry_dominant_relative_ift_jvp_rmse_mean"] <
                  row["labels_dominant_relative_ift_jvp_rmse_mean"]
                  for row in summaries),
              "geometry_dominant_paired_wins": sum(
                  row["geometry_dominant_relative_ift_jvp_rmse_paired_wins"]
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
            lock["model_protocol"] not in ("ABOK_Q3_ACTIVE_MODULATION_V3",
                                           "ABOK_Q3_MAIN_AUXILIARY_V4") or
            lock["systems"] != list(STEMS) or
            lock["bank_seeds"] != [101, 202, 303] or
            lock["train_seeds"] != [0, 1, 2] or
            lock["test_inputs_per_system"] != 24 or
            lock["directions_per_input_per_branch"] != 4 or
            lock["test_used_for_selection"]):
        raise ValueError("V3 subspace-physics protocol lock differs")
    out = root / "rebuttal_runs" / PROTOCOL
    if args.stage in ("prepare", "all"):
        banks = prepare(root, source_root, lock, config_path, out)
        print(json.dumps({"stage": "prepare", "banks": len(banks)}))
    if args.stage in ("evaluate", "all"):
        result = evaluate(root, lock, config_path, out, table, report)
        print(json.dumps({"status": result["status"],
                          "geometry_dominant_jvp_better_systems":
                          result["geometry_dominant_jvp_better_systems"]}, indent=2))


if __name__ == "__main__":
    main()
