"""Heat GA-NAR projector, allocation, and subspace response diagnostics."""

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
from scipy.sparse.linalg import splu

from ganar.data.geometry import GeometryBanks
from ganar.nrgd.build_geometry import _allocation_chunk
from ganar.nrgd.dominant_subspace import project_response_operator
from ganar.nrgd.finite_scale import estimate_standardized_response_scores
from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR


PROTOCOL = "ABOK_HEAT_GANAR_MECHANISM_V2"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_paths(workspace: Path, root: Path, bank: int, variant: str) -> tuple[Path, Path]:
    dataset = (workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE" /
               "data_store/processed/nonlinear_heat_fem/dataset.npz")
    target = (root / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1" /
              str(bank) / variant / "targets.npz")
    return dataset, target


def normalized_directions(rng: np.random.Generator, count: int,
                          shape: tuple[int, ...]) -> np.ndarray:
    value = rng.normal(size=(count, *shape))
    return value / np.linalg.norm(value, axis=-1, keepdims=True)


def prepare(workspace: Path, root: Path, lock: dict,
            lock_path: Path, out: Path) -> dict:
    prior = root / "rebuttal_runs/ABOK_HEAT_PHYSICAL_CONTROL_METRICS_V1/probes.npz"
    with np.load(prior, allow_pickle=False) as previous:
        indices = previous["jvp_indices"].astype(int)
    if len(indices) != lock["heldout_probe_count"]:
        raise ValueError("Held-out Heat probe count differs")
    dataset_path, _ = source_paths(workspace, root, 101, "physics_true")
    with np.load(dataset_path, allow_pickle=False) as dataset:
        q, z = dataset["q"], dataset["z"]
        q_scale, z_scale = dataset["q_scale"], dataset["z_scale"]
        q_mean, z_mean = dataset["q_mean"], dataset["z_mean"]
        test = dataset["test"].astype(int)
    if not np.isin(indices, test).all():
        raise ValueError("Heat mechanism probes are not held-out")
    rng = np.random.default_rng(lock["random_seed"])
    n = len(indices)
    d = q.shape[1]
    response_directions = normalized_directions(rng, n,
        (lock["response_directions"], d))
    hutch = rng.choice([-1.0, 1.0], size=(n, lock["hutchinson_probes"], d))
    dominant_latent = rng.normal(size=(n, 4, d))
    complement_latent = rng.normal(size=(n, 4, d))
    banks = GeometryBanks(response_directions, hutch,
                          dominant_latent, complement_latent)
    physics = make_system(lock["system"])
    scores = np.empty((n, lock["response_directions"]))
    for local, index in enumerate(indices):
        for direction, vector in enumerate(response_directions[local]):
            values, valid = estimate_standardized_response_scores(
                physics, z[index], q[index], q_scale, z_scale, vector,
                lock["response_scale"], hutch[local])
            if not valid or not np.isfinite(values).all():
                raise ValueError(f"Heat held-out response invalid: {index}/{direction}")
            scores[local, direction] = float(np.mean(values))
    moment = np.einsum("nk,nki,nkj->ij", scores, response_directions,
                       response_directions) / n
    operator, _, _ = project_response_operator(moment)
    rho_normalizers = {}
    projectors = {}
    for bank in lock["bank_seeds"]:
        mainstyle = (root / "rebuttal_runs/ABOK_Q2_HEAT_MAINSTYLE_TARGETS_V1" /
                     "nonlinear_heat_fem" / str(bank) / "targets.npz")
        with np.load(mainstyle, allow_pickle=False) as source:
            normalizer = float(source["rho_normalizer"])
            source_rho = source["rho"]
        for variant in lock["variants"]:
            _, target_path = source_paths(workspace, root, bank, variant)
            with np.load(target_path, allow_pickle=False) as target:
                if not np.array_equal(target["rho"], source_rho):
                    raise ValueError(f"Heat rho target differs from source: {bank}/{variant}")
                projectors[bank, variant] = target["projector"]
                rho_normalizers[bank, variant] = normalizer
    by_bank = {}
    for bank in lock["bank_seeds"]:
        projector = projectors[bank, "physics_true"]
        random = projectors[bank, "projector_random"]
        captures = {variant: float(np.trace(projectors[bank, variant] @ operator))
                    for variant in lock["variants"]}
        if not 0 <= min(captures.values()) or max(captures.values()) > 1.000001:
            raise ValueError("Held-out projector capture outside unit mass")
        subspace_directions = np.empty((n, lock["subspace_jvp_directions_per_input"],
                                        2, d))
        for local in range(n):
            for j in range(lock["subspace_jvp_directions_per_input"]):
                latent = rng.normal(size=d)
                for branch, operator_p in enumerate((projector, np.eye(d) - projector)):
                    direction = operator_p @ latent
                    subspace_directions[local, j, branch] = (
                        direction / np.linalg.norm(direction))
        physical_jvp = np.empty((*subspace_directions.shape[:-1], z.shape[1]))
        for local, index in enumerate(indices):
            factor = splu(physics.jacobian_state(z[index], q[index]).tocsc())
            param_jac = physics.jacobian_parameter(z[index], q[index])
            for j in range(lock["subspace_jvp_directions_per_input"]):
                for branch in range(2):
                    direction = subspace_directions[local, j, branch]
                    physical_jvp[local, j, branch] = factor.solve(
                        -param_jac @ (q_scale * direction)) / z_scale
        tau = d * scores.mean(axis=1)
        rho = tau / (tau + rho_normalizers[bank, "physics_true"])
        allocations = {}
        for variant in ("physics_true", "projector_random"):
            alloc, valid, _ = _allocation_chunk((lock["system"], q[indices], z[indices],
                q_scale, z_scale, projectors[bank, variant],
                lock["response_scale"], banks))
            if not valid.all() or not np.isfinite(alloc).all():
                raise ValueError(f"Heat held-out allocation failed: {bank}/{variant}")
            allocations[variant] = alloc / alloc.sum(axis=1, keepdims=True)
        allocations["allocation_uniform"] = allocations["physics_true"]
        folder = out / str(bank)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "targets.npz"
        np.savez_compressed(path, indices=indices,
                            q=q[indices], z=z[indices],
                            x_std=(q[indices] - q_mean) / q_scale,
                            y_std=(z[indices] - z_mean) / z_scale,
                            rho_star=rho,
                            pi_star_true=allocations["physics_true"],
                            pi_star_random=allocations["projector_random"],
                            projector_true=projector,
                            projector_random=random,
                            subspace_directions=subspace_directions,
                            physical_jvp_std=physical_jvp,
                            heldout_response_operator=operator)
        by_bank[str(bank)] = {"physical_projector_capture": captures["physics_true"],
                             "random_projector_capture": captures["projector_random"],
                             "capture_gain": (captures["physics_true"] -
                                              captures["projector_random"]),
                             "targets_sha256": sha(path)}
    manifest = {"status": "PASS_HEAT_GANAR_HELDOUT_MECHANISM_TARGETS",
                "banks": by_bank, "response_inputs": n,
                "response_directions": lock["response_directions"],
                "source_sha256": {"lock": sha(lock_path),
                                  "prior_physics_probes": sha(prior),
                                  "dataset": sha(dataset_path),
                                  "code": sha(Path(__file__))},
                "test_used_for_selection": False}
    out.mkdir(parents=True, exist_ok=True)
    (out / "target_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def evaluate_one(workspace: Path, root: Path, lock: dict,
                 out: Path, bank: int, variant: str, seed: int) -> dict:
    torch.set_num_threads(1)
    source = root / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_V1"
    config_path = source / "configs" / str(bank) / f"{variant}.json"
    config = json.loads(config_path.read_text())
    run_dir = source / "runs" / str(bank) / variant / str(seed)
    checkpoint_path = run_dir / "checkpoint.pt"
    metrics = json.loads((run_dir / "metrics.json").read_text())
    _, target_path = source_paths(workspace, root, bank, variant)
    if (metrics["checkpoint_sha256"] != sha(checkpoint_path) or
            metrics["config_sha256"] != sha(config_path) or
            metrics["target_sha256"] != sha(target_path)):
        raise ValueError(f"Heat mechanism checkpoint changed: {bank}/{variant}/{seed}")
    with np.load(out / str(bank) / "targets.npz", allow_pickle=False) as data:
        targets = {key: data[key] for key in data.files}
    with np.load(target_path, allow_pickle=False) as data:
        projector = data["projector"]
    model = PaperFaithfulGANR(projector.shape[0], targets["y_std"].shape[1],
                              projector, "softplus", hidden_dim=config["hidden_dim"],
                              ff_width=config["ff_width"], layers=config["layers"],
                              adapter_scale=config["adapter_scale"],
                              highway_seed=20261109 + seed,
                              learnable_layer_scale=config["learnable_layer_scale"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.double().eval()
    x = torch.as_tensor(targets["x_std"], dtype=torch.float64)
    y = targets["y_std"]
    with torch.no_grad():
        prediction, aux = model(x, return_aux=True, return_diagnostics=True)
        diagnostics = model.last_diagnostics
    pred = prediction.numpy()
    rho = aux["rho"].numpy()
    pi = aux["pi"].numpy()
    physical_pi = (targets["pi_star_random"] if variant == "projector_random"
                   else targets["pi_star_true"])
    rho_rmse = float(np.sqrt(np.mean((rho - targets["rho_star"]) ** 2)))
    pi_hellinger_squared = float(np.mean(1 - np.sum(
        np.sqrt(np.clip(pi * physical_pi, 0, 1)), axis=1)))
    modulation_rms = statistics.mean(float(torch.sqrt(
        item["modulation"].square().mean()).item() /
        (torch.sqrt(item["base_gate"].square().mean()).item() + 1e-12))
        for item in diagnostics)
    on_mse = float(np.mean((pred - y) ** 2))
    original_scale = model.adapter_scale
    model.adapter_scale = 0.0
    with torch.no_grad():
        off_pred = model(x).numpy()
    model.adapter_scale = original_scale
    off_mse = float(np.mean((off_pred - y) ** 2))
    subspace_errors = [[], []]
    for local in range(len(x)):
        sample = x[local:local + 1]
        for j in range(lock["subspace_jvp_directions_per_input"]):
            for branch in range(2):
                vector = torch.as_tensor(
                    targets["subspace_directions"][local, j, branch][None, :],
                    dtype=torch.float64)
                with torch.enable_grad():
                    _, derivative = torch.autograd.functional.jvp(
                        model, (sample,), (vector,), create_graph=False, strict=False)
                physical = targets["physical_jvp_std"][local, j, branch]
                subspace_errors[branch].append((derivative.detach().numpy().reshape(-1)
                                                - physical) ** 2)
    physical_jvp = targets["physical_jvp_std"]
    error_r = float(np.sqrt(np.sum(subspace_errors[0]) /
                            np.sum(physical_jvp[:, :, 0] ** 2)))
    error_c = float(np.sqrt(np.sum(subspace_errors[1]) /
                            np.sum(physical_jvp[:, :, 1] ** 2)))
    manifest = json.loads((out / "target_manifest.json").read_text())
    capture = manifest["banks"][str(bank)][
        "random_projector_capture" if variant == "projector_random"
        else "physical_projector_capture"]
    return {"bank_seed": bank, "variant": variant, "train_seed": seed,
            "heldout_response_mass_captured": capture,
            "rho_target_rmse": rho_rmse,
            "physical_pi_hellinger_squared": pi_hellinger_squared,
            "dominant_subspace_relative_jvp_rmse": error_r,
            "complement_subspace_relative_jvp_rmse": error_c,
            "layerwise_modulation_rms_ratio": modulation_rms,
            "modulation_on_test_subset_mse": on_mse,
            "modulation_off_test_subset_mse": off_mse,
            "modulation_mse_gain_pct": 100 * (1 - on_mse / off_mse),
            "source_checkpoint_sha256": sha(checkpoint_path),
            "source_targets_sha256": sha(out / str(bank) / "targets.npz"),
            "test_used_for_selection": False}


def evaluate(workspace: Path, root: Path, lock: dict, lock_path: Path,
             out: Path, table: Path, report: Path) -> dict:
    manifest_path = out / "target_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if (manifest["status"] != "PASS_HEAT_GANAR_HELDOUT_MECHANISM_TARGETS" or
            manifest["source_sha256"]["lock"] != sha(lock_path) or
            len(manifest["banks"]) != 3):
        raise ValueError("Heat mechanism targets incomplete")
    rows = []
    for bank in lock["bank_seeds"]:
        path = out / str(bank) / "targets.npz"
        if manifest["banks"][str(bank)]["targets_sha256"] != sha(path):
            raise ValueError(f"Heat mechanism targets changed: {bank}")
        for variant in lock["variants"]:
            for seed in lock["train_seeds"]:
                metrics_path = out / "runs" / str(bank) / variant / str(seed) / "metrics.json"
                if metrics_path.exists():
                    row = json.loads(metrics_path.read_text())
                    if row["source_targets_sha256"] != sha(path):
                        raise ValueError(f"Heat mechanism replay changed: {metrics_path}")
                else:
                    row = evaluate_one(workspace, root, lock, out, bank, variant, seed)
                    metrics_path.parent.mkdir(parents=True, exist_ok=True)
                    metrics_path.write_text(json.dumps(row, indent=2) + "\n")
                rows.append(row)
                print(json.dumps({"bank": bank, "variant": variant,
                                  "seed": seed,
                                  "dominant_jvp_error": row["dominant_subspace_relative_jvp_rmse"]}),
                      flush=True)
    if len(rows) != 27:
        raise ValueError("Heat mechanism model matrix incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fields = ("heldout_response_mass_captured", "rho_target_rmse",
              "physical_pi_hellinger_squared",
              "dominant_subspace_relative_jvp_rmse",
              "complement_subspace_relative_jvp_rmse",
              "layerwise_modulation_rms_ratio", "modulation_mse_gain_pct")
    summaries = []
    for variant in lock["variants"]:
        selected = [row for row in rows if row["variant"] == variant]
        summary = {"variant": variant}
        for field in fields:
            bank_means = [statistics.mean(row[field] for row in selected
                                          if row["bank_seed"] == bank)
                          for bank in lock["bank_seeds"]]
            summary[f"{field}_mean"] = statistics.mean(bank_means)
            summary[f"{field}_bank_sd"] = statistics.stdev(bank_means)
        summaries.append(summary)
    by_variant = {row["variant"]: row for row in summaries}
    comparisons = []
    for control in ("projector_random", "allocation_uniform"):
        paired = []
        for bank in lock["bank_seeds"]:
            for seed in lock["train_seeds"]:
                true = next(row for row in rows if row["variant"] == "physics_true"
                            and row["bank_seed"] == bank and row["train_seed"] == seed)
                other = next(row for row in rows if row["variant"] == control
                             and row["bank_seed"] == bank and row["train_seed"] == seed)
                paired.append((true, other))
        comparisons.append({"control": control,
            "dominant_jvp_paired_wins": sum(a["dominant_subspace_relative_jvp_rmse"] <
                                           b["dominant_subspace_relative_jvp_rmse"]
                                           for a, b in paired),
            "complement_jvp_paired_wins": sum(a["complement_subspace_relative_jvp_rmse"] <
                                             b["complement_subspace_relative_jvp_rmse"]
                                             for a, b in paired),
            "rho_calibration_paired_wins": sum(a["rho_target_rmse"] <
                                               b["rho_target_rmse"] for a, b in paired),
            "pi_calibration_paired_wins": sum(a["physical_pi_hellinger_squared"] <
                                              b["physical_pi_hellinger_squared"]
                                              for a, b in paired)})
    md = ["# ABok Heat GA-NAR-Specific Physical Diagnostics", "",
          "Matched physical, random-projector and uniform-allocation models are",
          "evaluated on all three independently sampled banks and all three paired",
          "training seeds. Held-out physical response energy is constructed from",
          "finite-scale implicit JVP variation. Projector capture is the mass",
          "`tr(P M_holdout)`. Dominant/complement JVP errors use the same",
          "physical P_R directions for all three model variants in each bank.",
          "rho RMSE and pi squared Hellinger measure held-out physical-target",
          "calibration; for random P, pi is evaluated against its own physically",
          "recomputed target. Layer-wise modulation is measured relative to",
          "preactivation RMS; switching it off is an intervention on the trained",
          "checkpoint. Values are mean±sample SD across three bank means.", "",
          "| Variant | Held-out P mass | rho RMSE | pi Hellinger² | Dominant JVP error | Complement JVP error | Layer modulation/base RMS | MSE gain from modulation (%) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for variant in lock["variants"]:
        row = by_variant[variant]
        md.append("| " + " | ".join((variant,
            f"{row['heldout_response_mass_captured_mean']:.5g}±"
            f"{row['heldout_response_mass_captured_bank_sd']:.3g}",
            f"{row['rho_target_rmse_mean']:.5g}",
            f"{row['physical_pi_hellinger_squared_mean']:.5g}",
            f"{row['dominant_subspace_relative_jvp_rmse_mean']:.5g}",
            f"{row['complement_subspace_relative_jvp_rmse_mean']:.5g}",
            f"{row['layerwise_modulation_rms_ratio_mean']:.5g}",
            f"{row['modulation_mse_gain_pct_mean']:.3f}")) + " |")
    md.extend(["", "| Physical versus control | Dominant-JVP paired gains | Complement-JVP paired gains | rho-calibration paired gains | pi-calibration paired gains |",
               "|---|---:|---:|---:|---:|"])
    for row in comparisons:
        md.append(f"| {row['control']} | {row['dominant_jvp_paired_wins']}/9 | "
                  f"{row['complement_jvp_paired_wins']}/9 | "
                  f"{row['rho_calibration_paired_wins']}/9 | "
                  f"{row['pi_calibration_paired_wins']}/9 |")
    md.extend(["", "The projector-capture and target-calibration columns diagnose",
               "physical descriptor fidelity, while subspace JVP errors diagnose",
               "the final predictor's physical response. They must not be conflated:",
               "better descriptor alignment need not imply better output derivatives.", ""])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(md))
    result = {"status": "PASS_HEAT_GANAR_SPECIFIC_METRICS_ALL_CONTROLS",
              "banks": len(lock["bank_seeds"]), "models": len(rows),
              "by_variant": summaries, "paired_comparisons": comparisons,
              "physical_projector_capture_better_banks": sum(
                  manifest["banks"][str(bank)]["capture_gain"] > 0
                  for bank in lock["bank_seeds"]),
              "test_used_for_selection": False,
              "source_sha256": {"lock": sha(lock_path),
                                "target_manifest": sha(manifest_path),
                                "table": sha(table), "report": sha(report),
                                "code": sha(Path(__file__))}}
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "evaluate", "all"), default="all")
    args = parser.parse_args()
    workspace, config_path, table, report = (path.resolve() for path in
        (args.workspace, args.config, args.table, args.report))
    root = workspace / "Rebuttal/ga_nar_rebuttal"
    lock = json.loads(config_path.read_text())
    if (lock["protocol_id"] != PROTOCOL or
            lock["source_protocol"] != "ABOK_Q2_HEAT_ATTRIBUTION_V1" or
            lock["bank_seeds"] != [101, 202, 303] or
            lock["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            lock["train_seeds"] != [0, 1, 2] or
            lock["heldout_probe_count"] != 16 or
            lock["test_used_for_selection"]):
        raise ValueError("Heat GA-NAR mechanism protocol lock differs")
    out = root / "rebuttal_runs" / PROTOCOL
    if args.stage in ("prepare", "all"):
        result = prepare(workspace, root, lock, config_path, out)
        print(json.dumps({"stage": "prepare", "banks": len(result["banks"])}))
    if args.stage in ("evaluate", "all"):
        result = evaluate(workspace, root, lock, config_path, out, table, report)
        print(json.dumps({"status": result["status"],
                          "physical_projector_capture_better_banks":
                          result["physical_projector_capture_better_banks"]}, indent=2))


if __name__ == "__main__":
    main()
