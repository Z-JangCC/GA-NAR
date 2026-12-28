"""Freeze, independently test, and report the V76 new-domain matrix."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.build_lrkz_cross_system_data_v74 import sha
from rebuttal.model_v69 import CalibratedGANR
from rebuttal.systems.cross_domain_v76 import load_system


def paths(root: Path, name: str) -> tuple[Path, Path, Path]:
    return (root / "rebuttal_runs/LRKZ_NEW_DOMAINS_DATA_V76" / name / "train_val.npz",
            root / "rebuttal_runs/LRKZ_NEW_DOMAINS_GEOMETRY_V76" / name / "targets.npz",
            root / "rebuttal_runs/LRKZ_NEW_DOMAINS_HOLDOUT_V77" / name / "labels.npz")


def verify_training(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    model_root = root / "rebuttal_runs/LRKZ_NEW_DOMAINS_TRAIN_V76"
    launch_path = model_root / "launch_summary.json"
    launch = json.loads(launch_path.read_text())
    if (config["protocol_id"] != "LRKZ_THREE_NEW_CROSS_DOMAIN_EQUILIBRIA_V76" or
            launch["status"] != "LRKZ_V76_ALL_NEW_DOMAIN_TRAININGS_COMPLETE" or
            launch["passed_jobs"] != 54 or launch["failed_jobs"] or
            launch["source_hashes"]["config"] != sha(config_path) or
            launch["source_hashes"]["runner"] != sha(root / "rebuttal/train_lrkz_new_domains_v76.py")):
        raise ValueError("V76 full training launch invalid")
    rows = []
    for name in config["systems"]:
        data_path, geometry_path, _ = paths(root, name)
        bank_manifest_path = geometry_path.with_name("manifest.json")
        bank_manifest = json.loads(bank_manifest_path.read_text())
        if (bank_manifest["status"] != "LRKZ_V76_NEW_DOMAIN_TRAIN_ONLY_GEOMETRY_GATE_PASS" or
                bank_manifest["source_hashes"]["targets"] != sha(geometry_path)):
            raise ValueError(f"V76 geometry gate invalid: {name}")
        with np.load(geometry_path, allow_pickle=False) as bank:
            projectors = bank["projectors"]
            rank = int(bank["rank"])
        if projectors.shape != (4, config["systems"][name]["input_dimension"],
                                config["systems"][name]["input_dimension"]):
            raise ValueError(f"V76 projector shape invalid: {name}")
        if any(abs(float(np.trace(projector)) - rank) > 1e-8
               for projector in projectors):
            raise ValueError(f"V76 projector rank invalid: {name}")
        for activation in config["activations"]:
            capacities = set()
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = model_root / name / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    hashes = metric["source_hashes"]
                    if (metric["status"] != "LRKZ_V76_NEW_DOMAIN_MATCHED_VALIDATION_CHECKPOINT" or
                            (metric["system"], metric["activation"], metric["variant"], metric["seed"]) !=
                            (name, activation, variant, seed) or
                            metric["epochs_completed"] != config["training"]["epochs"] or
                            metric["test_or_holdout_used_for_training_or_selection"] or
                            hashes["config"] != sha(config_path) or
                            hashes["train_val_data"] != sha(data_path) or
                            hashes["geometry"] != sha(geometry_path) or
                            hashes["geometry_manifest"] != sha(bank_manifest_path) or
                            hashes["system_code"] != sha(root / "rebuttal/systems/cross_domain_v76.py") or
                            hashes["model_v68"] != sha(root / "rebuttal/model_v68.py") or
                            hashes["model_v69"] != sha(root / "rebuttal/model_v69.py") or
                            hashes["runner"] != sha(root / "rebuttal/train_lrkz_new_domains_v76.py") or
                            hashes["checkpoint"] != sha(checkpoint_path)):
                        raise ValueError(f"V76 model provenance mismatch: {folder}")
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    if (payload["protocol_id"] != config["protocol_id"] or
                            not np.allclose(payload["state_dict"]["projector"].numpy(),
                                            projectors[projector_index], atol=1e-6, rtol=0)):
                        raise ValueError(f"V76 wrong projection: {folder}")
                    capacities.add(metric["trainable_parameters"])
                    rows.append({"system": name, "activation": activation,
                                 "variant": variant, "seed": seed,
                                 "parameters": metric["trainable_parameters"],
                                 "validation_mse": metric["validation_mse"],
                                 "validation_residual": metric["validation_residual"],
                                 "checkpoint_sha256": hashes["checkpoint"]})
            if len(capacities) != 1:
                raise ValueError(f"V76 unequal arm capacity: {name}/{activation}")
    if len(rows) != 54:
        raise ValueError("V76 missing matched models")
    report = {"status": "PASS_LRKZ_V76_54_MATCHED_NEW_DOMAIN_CHECKPOINTS",
              "systems": 3, "settings": 6, "models": 54,
              "same_capacity_and_training_budget": True,
              "test_or_holdout_used": False, "rows": rows,
              "source_hashes": {"config": sha(config_path),
                                "launch": sha(launch_path), "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def generate_holdout(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    audit_path = root / "audits/lrkz_new_domains_v76_training_verification.json"
    audit = json.loads(audit_path.read_text())
    if (audit["status"] != "PASS_LRKZ_V76_54_MATCHED_NEW_DOMAIN_CHECKPOINTS" or
            audit["models"] != 54 or audit["source_hashes"]["config"] != sha(config_path) or
            not config["generate_holdout_after_all_checkpoints_freeze"] or
            config["test_or_holdout_used_for_selection"]):
        raise ValueError("V77 requires all V76 models frozen")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    reports = []
    for name, spec in config["systems"].items():
        system = load_system(name)
        q = system.sample_parameters(config["holdout_count"], spec["holdout_seed"])
        z = system.solve_states(q)
        residual = np.asarray([
            np.linalg.norm(system.residual(state, parameter)) /
            math.sqrt(system.state_dimension)
            for state, parameter in zip(z, q)])
        if (q.shape != (config["holdout_count"], spec["input_dimension"]) or
                z.shape != (len(q), spec["state_dimension"]) or
                not np.isfinite(z).all() or residual.max() > 1e-8):
            raise ValueError(f"V77 solver labels invalid: {name}")
        data_path, _, _ = paths(root, name)
        with np.load(data_path, allow_pickle=False) as data:
            old = np.concatenate((data["q_train"], data["q_val"]))
        old_rows = {row.tobytes() for row in np.ascontiguousarray(old)}
        rows = [row.tobytes() for row in np.ascontiguousarray(q)]
        if len(set(rows)) != len(rows) or any(row in old_rows for row in rows):
            raise ValueError(f"V77 test input overlaps development: {name}")
        folder = output / name
        folder.mkdir(parents=True)
        label_path = folder / "labels.npz"
        np.savez_compressed(label_path, q=q, z=z, physical_residuals=residual)
        reports.append({"system": name, "domain": spec["domain"],
                        "count": len(q), "holdout_seed": spec["holdout_seed"],
                        "max_physical_residual": float(residual.max()),
                        "exact_input_overlap": 0, "labels_sha256": sha(label_path),
                        "development_data_sha256": sha(data_path)})
        print(f"V77 {name} labels generated", flush=True)
    report = {"status": "LRKZ_V77_THREE_NEW_DOMAIN_HOLDOUTS_UNEVALUATED",
              "systems": reports, "models_frozen_before_label_generation": 54,
              "test_or_holdout_used_for_selection": False,
              "source_hashes": {"config": sha(config_path),
                                "training_audit": sha(audit_path),
                                "generator": sha(Path(__file__))}}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def evaluate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    audit_path = root / "audits/lrkz_new_domains_v76_training_verification.json"
    audit = json.loads(audit_path.read_text())
    label_root = root / "rebuttal_runs/LRKZ_NEW_DOMAINS_HOLDOUT_V77"
    label_summary_path = label_root / "summary.json"
    labels = json.loads(label_summary_path.read_text())
    if (audit["status"] != "PASS_LRKZ_V76_54_MATCHED_NEW_DOMAIN_CHECKPOINTS" or
            labels["status"] != "LRKZ_V77_THREE_NEW_DOMAIN_HOLDOUTS_UNEVALUATED" or
            labels["models_frozen_before_label_generation"] != 54 or
            labels["source_hashes"]["training_audit"] != sha(audit_path) or
            labels["source_hashes"]["config"] != sha(config_path)):
        raise ValueError("V77 frozen source mismatch")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    model_root = root / "rebuttal_runs/LRKZ_NEW_DOMAINS_TRAIN_V76"
    torch.set_num_threads(4)
    rows = []
    for name in config["systems"]:
        data_path, geometry_path, label_path = paths(root, name)
        label_record = next(row for row in labels["systems"] if row["system"] == name)
        if label_record["labels_sha256"] != sha(label_path) or label_record["exact_input_overlap"]:
            raise ValueError(f"V77 label provenance mismatch: {name}")
        with np.load(data_path, allow_pickle=False) as data:
            q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                               ("q_mean", "q_scale", "z_mean", "z_scale"))
        with np.load(geometry_path, allow_pickle=False) as bank:
            projectors = bank["projectors"]
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        x = ((q - q_mean) / q_scale).astype(np.float32)
        y = ((z - z_mean) / z_scale).astype(np.float32)
        system = load_system(name)
        model_spec = config["model"]
        for activation in config["activations"]:
            for variant in config["variants"]:
                for seed in config["seeds"]:
                    folder = model_root / name / activation / variant / str(seed)
                    metric_path, checkpoint_path = folder / "metrics.json", folder / "checkpoint.pt"
                    metric = json.loads(metric_path.read_text())
                    if (metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                            metric["source_hashes"]["config"] != sha(config_path) or
                            metric["test_or_holdout_used_for_training_or_selection"]):
                        raise ValueError(f"V77 model provenance mismatch: {folder}")
                    projector_index = seed + 1 if variant == "projector_random" else 0
                    model = CalibratedGANR(
                        q.shape[1], z.shape[1], projectors[projector_index], activation,
                        hidden_dim=model_spec["hidden_dim"], ff_width=model_spec["ff_width"],
                        layers=model_spec["layers"], adapter_dim=model_spec["adapter_dim"],
                        controller_dim=model_spec["controller_dim"],
                        adapter_rank=model_spec["adapter_rank"],
                        adapter_scale=model_spec["adapter_scale"],
                        allocation_temperature=model_spec["allocation_temperature"])
                    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                    model.load_state_dict(payload["state_dict"], strict=True)
                    model = model.double().eval()
                    with torch.no_grad():
                        prediction = np.concatenate([
                            model(torch.from_numpy(x[start:start + 128]).double()).numpy()
                            for start in range(0, len(x), 128)])
                    physical = prediction * z_scale + z_mean
                    residual = np.asarray([
                        np.linalg.norm(system.residual(state, parameter)) /
                        math.sqrt(system.state_dimension)
                        for state, parameter in zip(physical, q)])
                    if not np.isfinite(prediction).all() or not np.isfinite(residual).all():
                        raise ValueError(f"V77 nonfinite output: {folder}")
                    vector_folder = output / name / activation / variant / str(seed)
                    vector_folder.mkdir(parents=True)
                    vector_path = vector_folder / "predictions.npz"
                    np.savez_compressed(vector_path, prediction_std=prediction,
                                        physical_prediction=physical,
                                        physical_residuals=residual)
                    rows.append({"system": name, "domain": config["systems"][name]["domain"],
                                 "activation": activation, "variant": variant,
                                 "seed": seed, "holdout_count": len(q),
                                 "residual_mean": float(residual.mean()),
                                 "mse_std": float(np.mean((prediction - y) ** 2)),
                                 "validation_residual": metric["validation_residual"],
                                 "validation_mse": metric["validation_mse"],
                                 "trainable_parameters": metric["trainable_parameters"],
                                 "checkpoint_sha256": sha(checkpoint_path),
                                 "metrics_sha256": sha(metric_path),
                                 "labels_sha256": sha(label_path),
                                 "vectors_sha256": sha(vector_path)})
                    print(f"V77 {name}/{activation}/{variant}/{seed} evaluated", flush=True)
    if len(rows) != 54:
        raise ValueError("V77 model matrix incomplete")
    lookup = {(row["system"], row["activation"], row["variant"], row["seed"]): row
              for row in rows}
    summaries, paired = [], []
    for name in config["systems"]:
        for activation in config["activations"]:
            for seed in config["seeds"]:
                capacities = {lookup[(name, activation, variant, seed)]["trainable_parameters"]
                              for variant in config["variants"]}
                if len(capacities) != 1:
                    raise ValueError("V77 unequal arm capacity")
                p = lookup[(name, activation, "physics_true", seed)]
                for variant in config["variants"][1:]:
                    c = lookup[(name, activation, variant, seed)]
                    paired.append({"system": name, "activation": activation,
                                   "seed": seed, "comparator": variant,
                                   "control_minus_physical_residual": c["residual_mean"] - p["residual_mean"],
                                   "control_minus_physical_mse": c["mse_std"] - p["mse_std"]})
            for variant in config["variants"]:
                part = [lookup[(name, activation, variant, seed)] for seed in config["seeds"]]
                summaries.append({"system": name, "activation": activation,
                                  "variant": variant, "seed_count": 3,
                                  "residual_mean": statistics.mean(row["residual_mean"] for row in part),
                                  "residual_sample_sd": statistics.stdev(row["residual_mean"] for row in part),
                                  "mse_mean": statistics.mean(row["mse_std"] for row in part),
                                  "mse_sample_sd": statistics.stdev(row["mse_std"] for row in part)})
    report = {"status": "LRKZ_V77_THREE_NEW_DOMAIN_FRESH_HOLDOUT_EVALUATED",
              "systems": 3, "settings": 6, "models": 54,
              "paired_rows": len(paired), "rows": rows,
              "summaries": summaries, "paired": paired,
              "model_selection_used_holdout": False,
              "all_settings_arms_seeds_reported": True,
              "source_hashes": {"config": sha(config_path),
                                "training_audit": sha(audit_path),
                                "label_summary": sha(label_summary_path),
                                "evaluator": sha(Path(__file__))}}
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def verify_evaluation(root: Path, summary_path: Path, output: Path) -> dict:
    report = json.loads(summary_path.read_text())
    config = json.loads((root / "configs/lrkz_new_domains_v76.json").read_text())
    if (report["status"] != "LRKZ_V77_THREE_NEW_DOMAIN_FRESH_HOLDOUT_EVALUATED" or
            report["models"] != 54 or report["paired_rows"] != 36 or
            report["model_selection_used_holdout"]):
        raise ValueError("V77 full evaluation absent")
    checked = 0
    for name in config["systems"]:
        data_path, _, label_path = paths(root, name)
        with np.load(data_path, allow_pickle=False) as data:
            z_mean, z_scale = data["z_mean"], data["z_scale"]
        with np.load(label_path, allow_pickle=False) as data:
            q, z = data["q"], data["z"]
        y = ((z - z_mean) / z_scale).astype(np.float32)
        system = load_system(name)
        for row in (r for r in report["rows"] if r["system"] == name):
            folder = summary_path.parent / name / row["activation"] / row["variant"] / str(row["seed"])
            vectors_path = folder / "predictions.npz"
            model_folder = (root / "rebuttal_runs/LRKZ_NEW_DOMAINS_TRAIN_V76" /
                            name / row["activation"] / row["variant"] / str(row["seed"]))
            if (row["labels_sha256"] != sha(label_path) or
                    row["vectors_sha256"] != sha(vectors_path) or
                    row["checkpoint_sha256"] != sha(model_folder / "checkpoint.pt") or
                    row["metrics_sha256"] != sha(model_folder / "metrics.json")):
                raise ValueError(f"V77 source mismatch: {vectors_path}")
            with np.load(vectors_path, allow_pickle=False) as vectors:
                prediction = vectors["prediction_std"]
                physical = vectors["physical_prediction"]
                residual = vectors["physical_residuals"]
            if (prediction.shape != y.shape or residual.shape != (len(q),) or
                    not np.allclose(physical, prediction * z_scale + z_mean,
                                    atol=1e-10, rtol=1e-10)):
                raise ValueError(f"V77 reconstruction invalid: {vectors_path}")
            replay = np.asarray([
                np.linalg.norm(system.residual(state, parameter)) /
                math.sqrt(system.state_dimension)
                for state, parameter in zip(physical, q)])
            if (not np.allclose(replay, residual, atol=1e-12, rtol=1e-12) or
                    abs(float(residual.mean()) - row["residual_mean"]) > 1e-12 or
                    abs(float(np.mean((prediction - y) ** 2)) - row["mse_std"]) > 1e-12):
                raise ValueError(f"V77 metric replay invalid: {vectors_path}")
            checked += 1
    if checked != 54:
        raise ValueError("V77 incomplete vector replay")
    verification = {"status": "PASS_LRKZ_V77_54_MODEL_VECTOR_AND_EQUATION_REPLAY",
                    "models": checked, "systems": 3, "settings": 6,
                    "source_hashes": {"evaluation": sha(summary_path),
                                      "verifier": sha(Path(__file__))}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(verification, indent=2) + "\n")
    return verification


def render(root: Path, summary_path: Path, markdown_path: Path,
           csv_path: Path) -> dict:
    data = json.loads(summary_path.read_text())
    config = json.loads((root / "configs/lrkz_new_domains_v76.json").read_text())
    if data["status"] != "LRKZ_V77_THREE_NEW_DOMAIN_FRESH_HOLDOUT_EVALUATED":
        raise ValueError("V77 complete evaluation required")
    lookup = {(row["system"], row["activation"], row["variant"]): row
              for row in data["summaries"]}
    lines = ["# LrKz V77: three newly implemented cross-domain systems", "",
             "3 systems x 2 activations x 3 matched P/R/U arms x 3 paired seeds; "
             "512 fresh solver-labeled inputs per system. All settings and seeds are reported. "
             "Lower is better. P uses train-only physical response geometry; "
             "R uses rank-matched random projection with physical allocation recomputed "
             "for that projection; U retains the physical projector and intensity "
             "with uniform allocation supervision.", ""]
    effects = {}
    for metric, title, sd_key in (("residual_mean", "Physical residual / sqrt(state dimension)",
                                   "residual_sample_sd"),
                                  ("mse_mean", "Standardized prediction MSE", "mse_sample_sd")):
        lines.extend([f"## {title}", "",
                      "| System | Activation | P mean +/- SD | R mean +/- SD | U mean +/- SD | P<R | P<U |",
                      "|---|---|---:|---:|---:|:---:|:---:|"])
        ratios = {variant: [] for variant in config["variants"][1:]}
        for name in config["systems"]:
            for activation in config["activations"]:
                rows = {variant: lookup[(name, activation, variant)]
                        for variant in config["variants"]}
                p = rows["physics_true"][metric]
                cells = [f"{rows[variant][metric]:.7g} +/- {rows[variant][sd_key]:.2g}"
                         for variant in config["variants"]]
                flags = []
                for variant in config["variants"][1:]:
                    ratios[variant].append(math.log(rows[variant][metric] / p))
                    flags.append("yes" if p < rows[variant][metric] else "no")
                lines.append(f"| {name} | {activation} | " + " | ".join(cells + flags) + " |")
        lines.append("")
        for variant, values in ratios.items():
            values = np.asarray(values)
            observed = float(values.mean())
            signs = np.asarray(list(itertools.product((-1., 1.), repeat=len(values))))
            p_value = float(np.mean((signs * values).mean(axis=1) >= observed - 1e-15))
            effects[f"{metric}/{variant}"] = {
                "setting_wins": int(np.sum(values > 0)),
                "settings": len(values),
                "geometric_mean_control_over_physical": math.exp(observed),
                "exact_one_sided_setting_sign_flip_p": p_value,
            }
            label = "R" if variant == "projector_random" else "U"
            lines.append(f"P vs {label}: {int(np.sum(values > 0))}/{len(values)} setting means; "
                         f"geometric {label}/P={math.exp(observed):.4f}; "
                         f"exact one-sided setting sign-flip p={p_value:.4f}.")
        lines.append("")
    lines.append("These stylized new systems extend domain and complexity coverage; "
                 "they do not replace the original submitted benchmarks or Appendix H controls.")
    lines.append("")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n".join(lines))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["system", "domain", "activation", "variant", "seed",
              "residual_mean", "mse_std", "validation_residual", "validation_mse",
              "checkpoint_sha256"]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in data["rows"]:
            writer.writerow({key: row[key] for key in fields})
    report = {"status": "LRKZ_V77_FULL_NEW_DOMAIN_MATRIX_RENDERED",
              "systems": 3, "settings": 6, "models": 54,
              "paired_effects": effects,
              "source_hashes": {"evaluation": sha(summary_path),
                                "markdown": sha(markdown_path),
                                "seed_csv": sha(csv_path), "builder": sha(Path(__file__))}}
    markdown_path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("verify-train", "holdout", "evaluate",
                                            "verify-eval", "table"), required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "verify-train":
        result = verify_training(root, args.config.resolve(), args.out.resolve())
    elif args.stage == "holdout":
        result = generate_holdout(root, args.config.resolve(), args.out.resolve())
    elif args.stage == "evaluate":
        result = evaluate(root, args.config.resolve(), args.out.resolve())
    elif args.stage == "verify-eval":
        result = verify_evaluation(root, args.summary.resolve(), args.out.resolve())
    else:
        result = render(root, args.summary.resolve(), args.markdown.resolve(),
                        args.csv.resolve())
    print(json.dumps({key: result[key] for key in
                      ("status", "models") if key in result}, indent=2))


if __name__ == "__main__":
    main()
