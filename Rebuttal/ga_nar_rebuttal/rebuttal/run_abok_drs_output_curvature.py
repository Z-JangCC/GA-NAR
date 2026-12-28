"""Finite-scale output-curvature error along train-side DRS subspaces."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.solvers import continue_from_center
from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_abok_q3_efficiency_frontier import STEMS
from rebuttal.run_abok_shallow_water_extension import random_projector, source_system


PROTOCOL = "ABOK_DRS_OUTPUT_CURVATURE_V1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def cohort(root: Path, source_root: Path, system_name: str, bank: int):
    if system_name == "nonlinear_heat_fem":
        dataset_path = (root.parents[1] / "GA_NAR_LW_LATEST_REPRO_RELEASE" /
                        "data_store/processed/nonlinear_heat_fem/dataset.npz")
        direction_path = (root / "rebuttal_runs/ABOK_HEAT_GANAR_MECHANISM_V2" /
                          str(bank) / "targets.npz")
        with np.load(dataset_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
            stats = {key: data[key] for key in
                     ("q_mean", "q_scale", "z_mean", "z_scale")}
            test = data["test"].astype(int)
        with np.load(direction_path, allow_pickle=False) as saved:
            indices = saved["indices"].astype(int)
            directions = saved["subspace_directions"]
            projector = saved["projector_true"]
        if not np.isin(indices, test).all():
            raise ValueError("Heat curvature input is not held out")
        system = make_system(system_name)
    else:
        base = root / "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1" / system_name / "24"
        dataset_path = base / "dataset.npz"
        direction_path = (root / "rebuttal_runs/ABOK_Q3_ACTIVE_MODULATION_V3_METRICS" /
                          system_name / str(bank) / "physical_subspace_probes.npz")
        with np.load(dataset_path, allow_pickle=False) as data:
            q, z = data["q_test"], data["z_test"]
            stats = {key: data[key] for key in
                     ("q_mean", "q_scale", "z_mean", "z_scale")}
        with np.load(direction_path, allow_pickle=False) as saved:
            indices = saved["test_indices"].astype(int)
            directions = saved["directions_std"]
        with np.load(base / "geometry" / f"bank_{bank}.npz",
                     allow_pickle=False) as geometry:
            projector = geometry["projector"]
        config = json.loads((root / "configs" / (STEMS[system_name] + ".json")).read_text())
        system = source_system(source_root, config)
    return system, q, z, stats, indices, directions, projector, dataset_path, direction_path


def endpoint_solution(system, system_name: str, z_center: np.ndarray,
                      q_center: np.ndarray, q_endpoint: np.ndarray) -> np.ndarray:
    if system_name == "nonlinear_heat_fem":
        path, valid, _ = continue_from_center(system, z_center, q_center, q_endpoint)
        if not valid:
            raise ValueError("Heat physical continuation failed at a curvature endpoint")
        return path[-1][0]
    return system.solve_state(q_endpoint)


def prepare(root: Path, source_root: Path, lock: dict, lock_path: Path,
            out: Path) -> list[dict]:
    prepared = []
    for system_name in [*lock["new_systems"], lock["heat_system"]]:
        for bank in lock["bank_seeds"]:
            (system, q, z, stats, indices, directions, projector,
             dataset_path, direction_path) = cohort(root, source_root,
                                                     system_name, bank)
            expected = (lock["heat_test_inputs"] if system_name == lock["heat_system"]
                        else lock["new_system_test_inputs"])
            if (len(indices) != expected or
                    directions.shape != (expected, lock["directions_per_subspace"],
                                         2, q.shape[1])):
                raise ValueError(f"Curvature probe dimensions differ: {system_name}/{bank}")
            identity = np.eye(projector.shape[0])
            for branch, operator in enumerate((projector, identity - projector)):
                projection_error = np.max(np.linalg.norm(
                    directions[:, :, branch] @ (identity - operator), axis=-1))
                if projection_error > 1e-7:
                    raise ValueError(f"Directions are not train-side subspace aligned: "
                                     f"{system_name}/{bank}/{branch}")
            physical = np.empty((len(indices), directions.shape[1], 2, z.shape[1]))
            physical_residual_max = 0.0
            h = lock["finite_scale_h"]
            for local, index in enumerate(indices):
                physical_residual_max = max(physical_residual_max,
                    float(np.max(np.abs(system.residual(z[index], q[index])))))
                for direction_no in range(directions.shape[1]):
                    for branch in range(2):
                        shift = h * stats["q_scale"] * directions[local, direction_no, branch]
                        plus = endpoint_solution(system, system_name, z[index], q[index],
                                                 q[index] + shift)
                        minus = endpoint_solution(system, system_name, z[index], q[index],
                                                  q[index] - shift)
                        physical[local, direction_no, branch] = (
                            (plus - 2 * z[index] + minus) /
                            (h * h * stats["z_scale"]))
            if physical_residual_max > 1e-8 or not np.isfinite(physical).all():
                raise ValueError(f"Physical curvature probes invalid: {system_name}/{bank}")
            folder = out / system_name / str(bank)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "physical_curvature.npz"
            np.savez_compressed(path, indices=indices,
                                directions_std=directions,
                                physical_curvature_std=physical,
                                physical_curvature_rms_by_branch=np.sqrt(
                                    np.mean(physical ** 2, axis=(0, 1, 3))))
            manifest = {"system": system_name, "bank_seed": bank,
                        "test_inputs": len(indices),
                        "directions_per_branch": directions.shape[1],
                        "physical_residual_max": physical_residual_max,
                        "source_sha256": {"lock": sha(lock_path),
                                          "dataset": sha(dataset_path),
                                          "train_side_directions": sha(direction_path),
                                          "physical_curvature": sha(path)},
                        "test_used_for_selection": False}
            (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
            prepared.append(manifest)
            print(json.dumps({"stage": "prepare", "system": system_name,
                              "bank": bank, "physical_curvature_rms":
                              np.sqrt(np.mean(physical ** 2)).item()}), flush=True)
    (out / "prepare_summary.json").write_text(json.dumps({
        "status": "PASS_LOCKED_TRAIN_SIDE_DRS_CURVATURE_PROBES",
        "banks": prepared, "test_used_for_selection": False,
    }, indent=2) + "\n")
    return prepared


def model_source(root: Path, lock: dict, system_name: str,
                 bank: int, variant: str, seed: int,
                 input_dim: int, output_dim: int):
    if system_name == lock["heat_system"]:
        source = root / "rebuttal_runs" / lock["heat_model_protocol"]
        config_path = source / "configs" / str(bank) / f"{variant}.json"
        config = json.loads(config_path.read_text())
        target_path = (root / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1" /
                       str(bank) / variant / "targets.npz")
        with np.load(target_path, allow_pickle=False) as targets:
            projector = targets["projector"]
        checkpoint_path = source / "runs" / str(bank) / variant / str(seed) / "checkpoint.pt"
        metrics_path = checkpoint_path.parent / "metrics.json"
        saved_metrics = json.loads(metrics_path.read_text())
        if (saved_metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                saved_metrics["config_sha256"] != sha(config_path) or
                saved_metrics["target_sha256"] != sha(target_path)):
            raise ValueError(f"Heat curvature model source changed: {bank}/{variant}/{seed}")
        highway_seed = 20261109 + seed
    else:
        frontier = root / "rebuttal_runs/ABOK_Q3_EFFICIENCY_FRONTIER_V1" / system_name / "24"
        model_protocol = (lock["new_system_geometry_model_protocol"]
                          if variant == "geometry" else
                          lock["new_system_labels_model_protocol"])
        source = root / "rebuttal_runs" / model_protocol / system_name
        if model_protocol == "ABOK_Q3_FIXED_VOLUME_MAIN_V2":
            source = root / "rebuttal_runs/ABOK_Q3_MAIN_AUXILIARY_V4" / system_name
        elif model_protocol == "ABOK_Q3_EFFICIENCY_FRONTIER_V1":
            source /= "24"
        config_path = source / "effective_config.json"
        config = json.loads(config_path.read_text())
        with np.load(frontier / "geometry" / f"bank_{bank}.npz",
                     allow_pickle=False) as geometry:
            projector = (geometry["projector"] if variant == "geometry" else
                         random_projector(input_dim, int(geometry["rank"]),
                                          20261110 + bank))
        run_variant = ("labels_fixed_volume" if
                       model_protocol == "ABOK_Q3_FIXED_VOLUME_MAIN_V2" else variant)
        checkpoint_path = (source / "runs" / run_variant / str(bank) / str(seed) /
                           "checkpoint.pt")
        saved_metrics = json.loads((checkpoint_path.parent / "metrics.json").read_text())
        if (saved_metrics["checkpoint_sha256"] != sha(checkpoint_path) or
                saved_metrics["protocol"] != model_protocol):
            raise ValueError(f"New-system curvature model source changed: "
                             f"{system_name}/{bank}/{variant}/{seed}")
        highway_seed = 20261110 + seed
    model = PaperFaithfulGANR(input_dim, output_dim, projector,
                              config["activation"] if system_name != lock["heat_system"]
                              else "softplus", hidden_dim=config["hidden_dim"],
                              ff_width=config["ff_width"], layers=config["layers"],
                              adapter_scale=config["adapter_scale"],
                              highway_seed=highway_seed,
                              learnable_layer_scale=config.get("learnable_layer_scale", True))
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)["state_dict"]
    if system_name != lock["heat_system"]:
        expected_layer_scale = config.get("learnable_layer_scale", True)
        if ("layer_scale" in state) != expected_layer_scale:
            raise ValueError("New-system curvature checkpoint has wrong layer-scale path")
    model.load_state_dict(state, strict=True)
    return model.double().eval(), checkpoint_path


def evaluate_one(root: Path, source_root: Path, lock: dict,
                 out: Path, system_name: str, bank: int,
                 variant: str, seed: int) -> dict:
    torch.set_num_threads(1)
    (system, q, z, stats, indices, directions, _, _, _) = cohort(
        root, source_root, system_name, bank)
    probe_path = out / system_name / str(bank) / "physical_curvature.npz"
    with np.load(probe_path, allow_pickle=False) as probes:
        physical = probes["physical_curvature_std"]
        if (not np.array_equal(probes["indices"], indices) or
                not np.array_equal(probes["directions_std"], directions)):
            raise ValueError(f"Curvature directions changed: {system_name}/{bank}")
    model, checkpoint = model_source(root, lock, system_name, bank, variant,
                                     seed, q.shape[1], z.shape[1])
    x = ((q[indices] - stats["q_mean"]) / stats["q_scale"]).astype(np.float64)
    h = lock["finite_scale_h"]
    shape = (len(indices), directions.shape[1], 2, z.shape[1])

    def predict(values: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return np.concatenate([
                model(torch.as_tensor(values[start:start + 256],
                                      dtype=torch.float64)).numpy()
                for start in range(0, len(values), 256)])

    center = predict(x)[:, None, None, :]
    plus = predict((x[:, None, None, :] + h * directions).reshape(-1, q.shape[1]))
    minus = predict((x[:, None, None, :] - h * directions).reshape(-1, q.shape[1]))
    curvature = (plus.reshape(shape) - 2 * center + minus.reshape(shape)) / (h * h)
    row = {"system": system_name, "bank_seed": bank, "variant": variant,
           "train_seed": seed, "finite_scale_h": h,
           "source_checkpoint_sha256": sha(checkpoint),
           "source_physical_curvature_sha256": sha(probe_path),
           "test_used_for_selection": False}
    for branch, label in enumerate(("dominant", "complement")):
        signal = float(np.sqrt(np.mean(physical[:, :, branch] ** 2)))
        error = float(np.sqrt(np.mean((curvature[:, :, branch] -
                                      physical[:, :, branch]) ** 2)))
        row[f"{label}_physical_curvature_rms"] = signal
        row[f"{label}_absolute_curvature_rmse"] = error
        row[f"{label}_relative_curvature_rmse"] = error / max(signal, 1e-12)
    return row


def evaluate(root: Path, source_root: Path, lock: dict, lock_path: Path,
             out: Path, table: Path, report: Path) -> dict:
    preparation = json.loads((out / "prepare_summary.json").read_text())
    if (preparation["status"] != "PASS_LOCKED_TRAIN_SIDE_DRS_CURVATURE_PROBES" or
            len(preparation["banks"]) != 18):
        raise ValueError("DRS physical curvature probe matrix incomplete")
    rows, summaries = [], []
    for system in [*lock["new_systems"], lock["heat_system"]]:
        variants = (("physics_true", "projector_random", "allocation_uniform")
                    if system == lock["heat_system"] else ("geometry", "labels"))
        for bank in lock["bank_seeds"]:
            path = out / system / str(bank) / "physical_curvature.npz"
            manifest = json.loads((out / system / str(bank) / "manifest.json").read_text())
            if (manifest["source_sha256"]["lock"] != sha(lock_path) or
                    manifest["source_sha256"]["physical_curvature"] != sha(path)):
                raise ValueError(f"Physical curvature source changed: {system}/{bank}")
            for variant in variants:
                for seed in lock["train_seeds"]:
                    metrics_path = out / system / str(bank) / variant / str(seed) / "metrics.json"
                    if metrics_path.exists():
                        row = json.loads(metrics_path.read_text())
                        if row["source_physical_curvature_sha256"] != sha(path):
                            raise ValueError(f"Curvature replay changed: {metrics_path}")
                    else:
                        row = evaluate_one(root, source_root, lock, out,
                                           system, bank, variant, seed)
                        metrics_path.parent.mkdir(parents=True, exist_ok=True)
                        metrics_path.write_text(json.dumps(row, indent=2) + "\n")
                    rows.append(row)
                    print(json.dumps({"system": system, "bank": bank,
                                      "variant": variant, "seed": seed,
                                      "dominant_relative_curvature_rmse":
                                      row["dominant_relative_curvature_rmse"]}), flush=True)
        selected = [row for row in rows if row["system"] == system]
        summary = {"system": system, "variants": list(variants)}
        for variant in variants:
            subset = [row for row in selected if row["variant"] == variant]
            if len(subset) != 9:
                raise ValueError(f"DRS curvature model matrix incomplete: {system}/{variant}")
            for branch in ("dominant", "complement"):
                for metric in ("physical_curvature_rms", "absolute_curvature_rmse",
                               "relative_curvature_rmse"):
                    field = f"{branch}_{metric}"
                    by_bank = [statistics.mean(row[field] for row in subset
                                               if row["bank_seed"] == bank)
                               for bank in lock["bank_seeds"]]
                    summary[f"{variant}_{field}_mean"] = statistics.mean(by_bank)
                    summary[f"{variant}_{field}_bank_sd"] = statistics.stdev(by_bank)
        reference = "physics_true" if system == lock["heat_system"] else "geometry"
        controls = (("projector_random", "allocation_uniform")
                    if system == lock["heat_system"] else ("labels",))
        for control in controls:
            for branch in ("dominant", "complement"):
                field = f"{branch}_relative_curvature_rmse"
                summary[f"{reference}_vs_{control}_{branch}_paired_wins"] = sum(
                    next(row[field] for row in selected
                         if row["variant"] == reference and row["bank_seed"] == bank
                         and row["train_seed"] == seed) <
                    next(row[field] for row in selected
                         if row["variant"] == control and row["bank_seed"] == bank
                         and row["train_seed"] == seed)
                    for bank in lock["bank_seeds"] for seed in lock["train_seeds"])
        summaries.append(summary)
    if len(rows) != 117 or len(summaries) != 6:
        raise ValueError("DRS curvature result matrix incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    md = ["# ABok Finite-Scale Output Curvature Along Train-Side DRS Subspaces", "",
          "The primary metric is the held-out error of standardized output",
          "curvature `[(f(q+h sigma_q n)-2f(q)+f(q-h sigma_q n))/h²]` with",
          "h=0.02. Directions n are fixed projections into each training",
          "bank's physical P_R and its complement. Physical targets are obtained",
          "from the original implicit solver on the same endpoints. Relative",
          "curvature RMSE is the absolute curvature RMSE divided by the physical",
          "curvature RMS; both are reported so weak-signal denominators are visible.",
          "All banks, seeds, both branches and both comparison arms are retained.",
          "Mean±sample SD is across the three independent center-bank means.", "",
          "| System | Geometry dominant err.±SD | Control dominant err.±SD | Geometry paired dominant wins | Physical dominant signal RMS | Geometry complement err.±SD | Control complement err.±SD | Geometry paired complement wins |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries[:5]:
        md.append("| " + " | ".join((row["system"],
            f"{row['geometry_dominant_relative_curvature_rmse_mean']:.5g}±"
            f"{row['geometry_dominant_relative_curvature_rmse_bank_sd']:.3g}",
            f"{row['labels_dominant_relative_curvature_rmse_mean']:.5g}±"
            f"{row['labels_dominant_relative_curvature_rmse_bank_sd']:.3g}",
            f"{row['geometry_vs_labels_dominant_paired_wins']}/9",
            f"{row['geometry_dominant_physical_curvature_rms_mean']:.5g}",
            f"{row['geometry_complement_relative_curvature_rmse_mean']:.5g}±"
            f"{row['geometry_complement_relative_curvature_rmse_bank_sd']:.3g}",
            f"{row['labels_complement_relative_curvature_rmse_mean']:.5g}±"
            f"{row['labels_complement_relative_curvature_rmse_bank_sd']:.3g}",
            f"{row['geometry_vs_labels_complement_paired_wins']}/9")) + " |")
    heat = summaries[-1]
    md.extend(["", "The original Heat FEM matched controls use the same",
               "train-side physical DRS directions for physical, random-projector",
               "and uniform-allocation models. Their complete bank/seed results",
               "and both physical-signal RMS values are in the source CSV.", "",
               "| Heat variant | Dominant relative curvature err.±SD | Complement err.±SD |",
               "|---|---:|---:|"])
    for variant in heat["variants"]:
        md.append("| " + " | ".join((variant,
            f"{heat[f'{variant}_dominant_relative_curvature_rmse_mean']:.5g}±"
            f"{heat[f'{variant}_dominant_relative_curvature_rmse_bank_sd']:.3g}",
            f"{heat[f'{variant}_complement_relative_curvature_rmse_mean']:.5g}±"
            f"{heat[f'{variant}_complement_relative_curvature_rmse_bank_sd']:.3g}")) + " |")
    for control in ("projector_random", "allocation_uniform"):
        md.append(f"Physical vs {control}: dominant paired wins "
                  f"{heat[f'physics_true_vs_{control}_dominant_paired_wins']}/9; "
                  f"complement wins {heat[f'physics_true_vs_{control}_complement_paired_wins']}/9.")
    md.extend(["", "This is an output-level metric targeted to the finite-scale",
               "directional-response variation used by GA-NAR. It is separate",
               "from pointwise MSE, residual and internal projector capture.",
               "No favorable subset of banks, directions or seeds was selected.", ""])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(md))
    result = {"status": "PASS_LOCKED_DRS_OUTPUT_CURVATURE_ALL_SYSTEMS",
              "systems": summaries, "model_evaluations": len(rows),
              "new_system_geometry_dominant_better_systems": sum(
                  row["geometry_dominant_relative_curvature_rmse_mean"] <
                  row["labels_dominant_relative_curvature_rmse_mean"]
                  for row in summaries[:5]),
              "new_system_geometry_dominant_paired_wins": sum(
                  row["geometry_vs_labels_dominant_paired_wins"]
                  for row in summaries[:5]),
              "heat_physical_dominant_paired_wins_vs_random":
                  heat["physics_true_vs_projector_random_dominant_paired_wins"],
              "heat_physical_dominant_paired_wins_vs_uniform":
                  heat["physics_true_vs_allocation_uniform_dominant_paired_wins"],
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
    if (lock["protocol_id"] not in
            (PROTOCOL, "ABOK_DRS_OUTPUT_CURVATURE_FIXED_VOLUME_V3") or
            lock["finite_scale_h"] != 0.02 or
            lock["new_systems"] != list(STEMS) or
            lock["heat_system"] != "nonlinear_heat_fem" or
            lock["bank_seeds"] != [101, 202, 303] or
            lock["train_seeds"] != [0, 1, 2] or
            lock["directions_per_subspace"] != 4 or
            lock["test_used_for_selection"]):
        raise ValueError("Finite-scale DRS curvature protocol lock differs")
    out = root / "rebuttal_runs" / lock["protocol_id"]
    if args.stage in ("prepare", "all"):
        rows = prepare(root, source_root, lock, config_path, out)
        print(json.dumps({"stage": "prepare", "banks": len(rows)}))
    if args.stage in ("evaluate", "all"):
        result = evaluate(root, source_root, lock, config_path, out, table, report)
        print(json.dumps({"status": result["status"],
                          "new_system_geometry_dominant_better_systems":
                          result["new_system_geometry_dominant_better_systems"],
                          "heat_physical_dominant_paired_wins_vs_random":
                          result["heat_physical_dominant_paired_wins_vs_random"]},
                         indent=2))


if __name__ == "__main__":
    main()
