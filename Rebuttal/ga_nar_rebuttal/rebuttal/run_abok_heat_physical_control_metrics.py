"""Compare matched Heat physical/random/uniform models on implicit JVPs."""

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
from scipy.sparse.linalg import splu, spsolve

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR


PROTOCOL = "ABOK_HEAT_PHYSICAL_CONTROL_METRICS_V1"


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(workspace: Path, root: Path, lock: dict, lock_path: Path,
            out: Path) -> dict:
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    dataset_path = release / "data_store/processed/nonlinear_heat_fem/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        test = data["test"].astype(int)
        q_scale, z_scale = data["q_scale"], data["z_scale"]
    rng = np.random.default_rng(lock["test_index_seed"])
    order = rng.permutation(test)
    jvp_ids = order[:lock["jvp_test_inputs"]]
    correction_ids = order[lock["jvp_test_inputs"]:
                           lock["jvp_test_inputs"] + lock["newton_correction_test_inputs"]]
    direction_rng = np.random.default_rng(lock["direction_seed"])
    directions = direction_rng.normal(size=(len(jvp_ids),
                                            lock["jvp_directions_per_input"], q.shape[1]))
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    physics = make_system(lock["system"])
    physical_jvp = np.empty((len(jvp_ids), directions.shape[1], z.shape[1]))
    residual_max = 0.0
    for local, index in enumerate(jvp_ids):
        residual_max = max(residual_max,
                           float(np.max(np.abs(physics.residual(z[index], q[index])))))
        factor = splu(physics.jacobian_state(z[index], q[index]).tocsc())
        parameter_jacobian = physics.jacobian_parameter(z[index], q[index])
        for probe, direction in enumerate(directions[local]):
            physical_jvp[local, probe] = factor.solve(
                -parameter_jacobian @ (q_scale * direction)) / z_scale
    if residual_max > 1e-8 or not np.isfinite(physical_jvp).all():
        raise ValueError("Heat physical JVP probe construction failed")
    out.mkdir(parents=True, exist_ok=True)
    probes_path = out / "probes.npz"
    if probes_path.exists():
        with np.load(probes_path, allow_pickle=False) as saved:
            if (not np.array_equal(saved["jvp_indices"], jvp_ids) or
                    not np.array_equal(saved["correction_indices"], correction_ids) or
                    not np.allclose(saved["physical_jvp_std"], physical_jvp,
                                    rtol=0, atol=1e-9)):
                raise ValueError("Existing Heat physical probes differ")
    else:
        np.savez_compressed(probes_path, jvp_indices=jvp_ids,
                            correction_indices=correction_ids,
                            directions_std=directions,
                            physical_jvp_std=physical_jvp)
    manifest = {"status": "PASS_HEAT_PHYSICAL_CONTROL_PROBES",
                "jvp_indices": jvp_ids.tolist(),
                "correction_indices": correction_ids.tolist(),
                "directions_per_input": directions.shape[1],
                "max_true_equilibrium_residual": residual_max,
                "source_sha256": {"lock": sha(lock_path),
                                  "dataset": sha(dataset_path),
                                  "probes": sha(probes_path)},
                "test_used_for_selection": False}
    (out / "probe_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def evaluate_one(workspace: Path, root: Path, lock: dict, out: Path,
                 bank: int, variant: str, seed: int) -> dict:
    torch.set_num_threads(1)
    release = workspace / "GA_NAR_LW_LATEST_REPRO_RELEASE"
    dataset_path = release / "data_store/processed/nonlinear_heat_fem/dataset.npz"
    with np.load(dataset_path, allow_pickle=False) as data:
        q, z = data["q"], data["z"]
        q_mean, q_scale = data["q_mean"], data["q_scale"]
        z_mean, z_scale = data["z_mean"], data["z_scale"]
    probe_path = out / "probes.npz"
    with np.load(probe_path, allow_pickle=False) as probes:
        jvp_ids = probes["jvp_indices"].astype(int)
        correction_ids = probes["correction_indices"].astype(int)
        directions = probes["directions_std"]
        physical_jvp = probes["physical_jvp_std"]
    source = root / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_V1"
    target_path = (root / "rebuttal_runs/ABOK_Q2_HEAT_ATTRIBUTION_TARGETS_V1" /
                   str(bank) / variant / "targets.npz")
    with np.load(target_path, allow_pickle=False) as target:
        projector = target["projector"]
    config_path = source / "configs" / str(bank) / f"{variant}.json"
    config = json.loads(config_path.read_text())
    run_dir = source / "runs" / str(bank) / variant / str(seed)
    checkpoint_path = run_dir / "checkpoint.pt"
    archived = json.loads((run_dir / "metrics.json").read_text())
    if (archived["checkpoint_sha256"] != sha(checkpoint_path) or
            archived["config_sha256"] != sha(config_path) or
            archived["target_sha256"] != sha(target_path) or
            archived["dataset_sha256"] != sha(dataset_path)):
        raise ValueError(f"Heat source checkpoint differs: {bank}/{variant}/{seed}")
    model = PaperFaithfulGANR(q.shape[1], z.shape[1], projector, "softplus",
                              hidden_dim=config["hidden_dim"],
                              ff_width=config["ff_width"], layers=config["layers"],
                              adapter_scale=config["adapter_scale"],
                              highway_seed=20261109 + seed,
                              learnable_layer_scale=config["learnable_layer_scale"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.double().eval()
    x = ((q - q_mean) / q_scale).astype(np.float64)
    errors, cosines = [], []
    for local, index in enumerate(jvp_ids):
        sample = torch.as_tensor(x[index:index + 1], dtype=torch.float64)
        for probe, direction in enumerate(directions[local]):
            vector = torch.as_tensor(direction[None, :], dtype=torch.float64)
            with torch.enable_grad():
                _, derivative = torch.autograd.functional.jvp(
                    model, (sample,), (vector,), create_graph=False, strict=False)
            predicted = derivative.detach().numpy().reshape(-1)
            physical = physical_jvp[local, probe]
            errors.append((predicted - physical) ** 2)
            cosines.append(float(np.dot(predicted, physical) /
                                 max(np.linalg.norm(predicted) *
                                     np.linalg.norm(physical), 1e-12)))
    physics = make_system(lock["system"])
    with torch.no_grad():
        prediction_std = np.concatenate([
            model(torch.as_tensor(x[batch], dtype=torch.float64)).numpy()
            for batch in np.array_split(correction_ids, 4)])
    prediction = prediction_std * z_scale + z_mean
    correction, residuals = [], []
    for state, index in zip(prediction, correction_ids):
        residual = physics.residual(state, q[index])
        step = spsolve(physics.jacobian_state(state, q[index]), residual)
        correction.append(step / z_scale)
        residuals.append(float(np.linalg.norm(residual) /
                               math.sqrt(physics.state_dimension)))
    return {"bank_seed": bank, "variant": variant, "train_seed": seed,
            "relative_implicit_jvp_rmse": float(np.sqrt(
                np.sum(errors) / np.sum(physical_jvp ** 2))),
            "mean_jvp_cosine": statistics.mean(cosines),
            "newton_correction_standardized_rms": float(np.sqrt(
                np.mean(np.asarray(correction) ** 2))),
            "physical_residual_rms_mean": statistics.mean(residuals),
            "source_checkpoint_sha256": sha(checkpoint_path),
            "source_target_sha256": sha(target_path),
            "source_probe_sha256": sha(probe_path),
            "test_used_for_selection": False}


def evaluate(workspace: Path, root: Path, lock: dict, lock_path: Path,
             out: Path, table: Path, report: Path) -> dict:
    probe_manifest = json.loads((out / "probe_manifest.json").read_text())
    attribution_path = root / lock["source_attribution_audit"]
    attribution = json.loads(attribution_path.read_text())
    if (probe_manifest["status"] != "PASS_HEAT_PHYSICAL_CONTROL_PROBES" or
            probe_manifest["source_sha256"]["lock"] != sha(lock_path) or
            attribution["status"] !=
            "PASS_27_MATCHED_ACTIVE_HEAT_ATTRIBUTION_REPLAYS_EXPLORATORY" or
            len(attribution["rows"]) != 27):
        raise ValueError("Matched Heat control sources incomplete")
    rows = []
    for bank in lock["bank_seeds"]:
        for variant in lock["variants"]:
            for seed in lock["train_seeds"]:
                path = out / str(bank) / variant / str(seed) / "metrics.json"
                if path.is_file():
                    row = json.loads(path.read_text())
                    if row["source_probe_sha256"] != sha(out / "probes.npz"):
                        raise ValueError(f"Heat physical probe result changed: {path}")
                else:
                    row = evaluate_one(workspace, root, lock, out, bank, variant, seed)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(json.dumps(row, indent=2) + "\n")
                rows.append(row)
                print(json.dumps({"bank": bank, "variant": variant,
                                  "seed": seed,
                                  "jvp_rmse": row["relative_implicit_jvp_rmse"]}),
                      flush=True)
    if len(rows) != 27:
        raise ValueError("Matched Heat physical metrics incomplete")
    table.parent.mkdir(parents=True, exist_ok=True)
    with table.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    measures = ("relative_implicit_jvp_rmse", "mean_jvp_cosine",
                "newton_correction_standardized_rms", "physical_residual_rms_mean")
    by_variant = []
    for variant in lock["variants"]:
        selected = [row for row in rows if row["variant"] == variant]
        summary = {"variant": variant}
        for measure in measures:
            bank_values = [statistics.mean(row[measure] for row in selected
                                           if row["bank_seed"] == bank)
                           for bank in lock["bank_seeds"]]
            summary[f"{measure}_mean"] = statistics.mean(bank_values)
            summary[f"{measure}_bank_sd"] = statistics.stdev(bank_values)
        by_variant.append(summary)
    by_name = {row["variant"]: row for row in by_variant}
    paired = []
    for bank in lock["bank_seeds"]:
        for seed in lock["train_seeds"]:
            trio = {row["variant"]: row for row in rows
                    if row["bank_seed"] == bank and row["train_seed"] == seed}
            for control in ("projector_random", "allocation_uniform"):
                paired.append({"bank_seed": bank, "train_seed": seed,
                               "control": control,
                               **{f"physical_minus_control_{measure}":
                                  trio["physics_true"][measure] - trio[control][measure]
                                  for measure in measures}})
    md = ["# ABok Heat Matched Physical-Control Consistency Metrics", "",
          "The original three center banks, three train seeds and all three",
          "capacity-matched active variants are retained. On the same locked",
          "held-out Heat inputs, the physical implicit-function-theorem JVP",
          "`-F_z^{-1}F_q v` is compared with each trained model's automatic JVP.",
          "A separate held-out subset measures one-step Newton correction",
          "and physical residual. Lower JVP RMSE, correction and residual are",
          "better; higher cosine is better. Values are mean±sample SD across",
          "three center-bank means.", "",
          "| Variant | Test MSE | JVP relative RMSE±SD | JVP cosine±SD | Newton correction±SD | Physical residual±SD |",
          "|---|---:|---:|---:|---:|---:|"]
    old_by_name = {row["variant"]: row for row in attribution["by_variant"]}
    for variant in lock["variants"]:
        row = by_name[variant]
        old = old_by_name[variant]
        md.append("| " + " | ".join((variant, f"{old['mse_mean']:.8g}",
            f"{row['relative_implicit_jvp_rmse_mean']:.6g}±"
            f"{row['relative_implicit_jvp_rmse_bank_sd']:.3g}",
            f"{row['mean_jvp_cosine_mean']:.6g}±"
            f"{row['mean_jvp_cosine_bank_sd']:.3g}",
            f"{row['newton_correction_standardized_rms_mean']:.6g}±"
            f"{row['newton_correction_standardized_rms_bank_sd']:.3g}",
            f"{row['physical_residual_rms_mean_mean']:.6g}±"
            f"{row['physical_residual_rms_mean_bank_sd']:.3g}")) + " |")
    md.extend(["", "| Physical versus control | JVP RMSE paired wins | Newton correction paired wins | Residual paired wins |",
               "|---|---:|---:|---:|"])
    for control in ("projector_random", "allocation_uniform"):
        subset = [row for row in paired if row["control"] == control]
        wins = [sum(row[f"physical_minus_control_{measure}"] < 0
                    for row in subset)
                for measure in ("relative_implicit_jvp_rmse",
                                "newton_correction_standardized_rms",
                                "physical_residual_rms_mean")]
        md.append(f"| {control} | {wins[0]}/9 | {wins[1]}/9 | {wins[2]}/9 |")
    md.extend(["", "Every bank, seed, variant, and measured direction is retained.",
               "Pointwise MSE and physical consistency are reported separately;",
               "a smaller MSE alone does not establish a smaller derivative",
               "error or a smaller equilibrium correction. The paired-control",
               "results above determine whether that distinction is observed",
               "in this Heat cohort.", ""])
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(md))
    result = {"status": "PASS_MATCHED_HEAT_PHYSICAL_CONTROL_METRIC_REPLAYS",
              "variant_rows": len(rows), "by_variant": by_variant,
              "paired": paired, "test_used_for_selection": False,
              "source_sha256": {"lock": sha(lock_path),
                                "attribution": sha(attribution_path),
                                "probes": sha(out / "probes.npz"),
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
            lock["source_attribution_protocol"] != "ABOK_Q2_HEAT_ATTRIBUTION_V1" or
            lock["variants"] != ["physics_true", "projector_random", "allocation_uniform"] or
            lock["bank_seeds"] != [101, 202, 303] or
            lock["train_seeds"] != [0, 1, 2] or
            lock["test_used_for_selection"]):
        raise ValueError("Heat physical-control protocol lock differs")
    out = root / "rebuttal_runs" / PROTOCOL
    if args.stage in ("prepare", "all"):
        manifest = prepare(workspace, root, lock, config_path, out)
        print(json.dumps({"stage": "prepare", "jvp_inputs": len(manifest["jvp_indices"])}))
    if args.stage in ("evaluate", "all"):
        result = evaluate(workspace, root, lock, config_path, out, table, report)
        print(json.dumps({"status": result["status"],
                          "variants": len(result["by_variant"]),
                          "paired_rows": len(result["paired"])}, indent=2))


if __name__ == "__main__":
    main()
