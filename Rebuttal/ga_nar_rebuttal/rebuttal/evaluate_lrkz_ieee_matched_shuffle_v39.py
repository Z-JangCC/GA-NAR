"""Matched frozen pi-shuffle intervention across physical/random/uniform arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ganar.systems import make_system
from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, VARIANTS, BUDGET


MODES = ["natural", "pi_shuffled", "rho_pi_shuffled"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def derangement(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    for _ in range(100):
        result = rng.permutation(count)
        if np.all(result != np.arange(count)):
            return result
    raise ValueError("fixed-seed V39 derangement not found")


def evaluate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_MATCHED_ARM_DESCRIPTOR_SHUFFLE_V39" or
            config["status"] != "LOCKED_BEFORE_V39_LABEL_GENERATION" or
            config["activations"] != ACTIVATIONS or config["variants"] != VARIANTS or
            config["seeds"] != [0, 1, 2] or config["modes"] != MODES or
            config["shuffle_seed_by_model_seed"] != [2026113900, 2026113901, 2026113902] or
            config["heldout_count"] != 1000 or
            not config["projector_and_model_weights_fixed_within_each_arm"] or
            not config["beta_natural_in_all_modes"] or
            not config["all_54_models_and_unfavorable_rows_reported"] or
            config["test_used_for_training_or_selection"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V39 frozen matched intervention protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V39 evaluation exists: {output}")
    labels_path = root / "rebuttal_runs/LRKZ_IEEE_MATCHED_HOLDOUT_V39/labels.npz"
    labels_summary_path = labels_path.with_name("summary.json")
    labels_summary = json.loads(labels_summary_path.read_text())
    if (labels_summary["status"] != "LRKZ_V39_NEW_IEEE_MATCHED_SHUFFLE_LABELS_UNEVALUATED" or
            labels_summary["source_hashes"]["config"] != sha(config_path) or
            labels_summary["source_hashes"]["labels"] != sha(labels_path) or
            labels_summary["input_overlap_original"] or
            not labels_summary["models_frozen_before_holdout_generation"]):
        raise ValueError("V39 physical labels changed")
    with np.load(labels_path, allow_pickle=False) as labels:
        q, z = labels["q"], labels["z"]
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, z_mean, z_scale = (data[key] for key in
                                           ("q_mean", "q_scale", "z_mean", "z_scale"))
        retained, removed = (data[key].astype(int) for key in
                             ("retained_output_indices", "removed_output_indices"))
        fixed = data["fixed_output_values"]
        output_dim = data["z"].shape[1]
    targets_path = root / config["source_targets"]
    with np.load(targets_path, allow_pickle=False) as targets:
        projectors = targets["projectors"]
    training_path = root / config["source_training_protocol"]
    training = json.loads(training_path.read_text())
    if training["training"] != BUDGET:
        raise ValueError("V36 source budget changed")
    x = torch.from_numpy(((q - q_mean) / q_scale).astype(np.float32)).double()
    y = ((z[:, retained] - z_mean) / z_scale).astype(np.float32)
    physics = make_system("ieee118_acpf")
    model_root = root / config["source_models"]
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rows = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in config["seeds"]:
                index = seed + 1 if variant == "projector_random" else 0
                model_folder = model_root / activation / variant / str(seed)
                checkpoint_path = model_folder / "checkpoint.pt"
                metric_path = model_folder / "metrics.json"
                metric = json.loads(metric_path.read_text())
                if (metric["status"] != "LRKZ_V36_IEEE_SCALE_POINT_ONE_ACTIVE_VALIDATION_ONLY" or
                        metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric["source_hashes"]["targets"] != sha(targets_path) or
                        metric["test_used_for_selection_or_training"]):
                    raise ValueError(f"V39 frozen model invalid: {activation}/{variant}/{seed}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(q.shape[1], output_dim, projectors[index],
                                          activation, adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                permutation = derangement(len(q), config["shuffle_seed_by_model_seed"][seed])
                perm_tensor = torch.from_numpy(permutation)
                with torch.no_grad():
                    natural, aux = model(x, return_aux=True)
                    predictions = {
                        "natural": natural.numpy(),
                        "pi_shuffled": model(x, controls={"pi": aux["pi"][perm_tensor]}).numpy(),
                        "rho_pi_shuffled": model(x, controls={"rho": aux["rho"][perm_tensor],
                                                               "pi": aux["pi"][perm_tensor]}).numpy(),
                    }
                values = {}
                saved = {"permutation": permutation, "rho_predicted": aux["rho"].numpy(),
                         "pi_predicted": aux["pi"].numpy()}
                for mode in MODES:
                    pred = predictions[mode]
                    mse = float(np.mean((pred - y) ** 2))
                    physical = np.empty((len(q), len(retained) + len(removed)))
                    physical[:, retained] = pred * z_scale + z_mean
                    physical[:, removed] = fixed
                    residual = np.asarray([
                        np.linalg.norm(physics.residual(state, parameter)) /
                        math.sqrt(physics.state_dimension) for state, parameter in zip(physical, q)])
                    if not np.isfinite(pred).all() or not np.isfinite(residual).all():
                        raise ValueError(f"nonfinite V39 intervention: {activation}/{variant}/{seed}/{mode}")
                    values[mode] = {"mse_std": mse, "residual_mean": float(residual.mean())}
                    saved[f"{mode}_prediction_std"] = pred
                    saved[f"{mode}_physical_residuals"] = residual
                for mode in MODES[1:]:
                    values[mode]["residual_penalty_pct"] = (
                        100 * (values[mode]["residual_mean"] - values["natural"]["residual_mean"])
                        / values["natural"]["residual_mean"])
                    values[mode]["mse_penalty_pct"] = (
                        100 * (values[mode]["mse_std"] - values["natural"]["mse_std"])
                        / values["natural"]["mse_std"])
                folder = output / activation / variant / str(seed)
                folder.mkdir(parents=True)
                vectors_path = folder / "interventions.npz"
                np.savez_compressed(vectors_path, **saved)
                rows.append({"activation": activation, "variant": variant, "seed": seed,
                             "values": values, "checkpoint_sha256": sha(checkpoint_path),
                             "training_metrics_sha256": sha(metric_path),
                             "labels_sha256": sha(labels_path),
                             "vectors_sha256": sha(vectors_path),
                             "permutation_sha256": hashlib.sha256(permutation.tobytes()).hexdigest()})
                print(f"V39 {activation}/{variant}/{seed} three modes complete", flush=True)
    if len(rows) != 54:
        raise ValueError("V39 54-model coverage incomplete")
    lookup = {(row["activation"], row["variant"], row["seed"]): row for row in rows}
    interactions = []
    for activation in ACTIVATIONS:
        for seed in config["seeds"]:
            physical = lookup[(activation, "physics_true", seed)]
            for comparator in ("projector_random", "allocation_uniform"):
                control = lookup[(activation, comparator, seed)]
                for mode in MODES[1:]:
                    interactions.append({
                        "activation": activation, "seed": seed, "comparator_arm": comparator,
                        "mode": mode,
                        "physical_residual_penalty_pct": physical["values"][mode]["residual_penalty_pct"],
                        "control_residual_penalty_pct": control["values"][mode]["residual_penalty_pct"],
                        "physical_minus_control_residual_penalty_pct": (
                            physical["values"][mode]["residual_penalty_pct"] -
                            control["values"][mode]["residual_penalty_pct"]),
                    })
    summaries = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            part = [row for row in rows if row["activation"] == activation and row["variant"] == variant]
            for mode in MODES:
                summaries.append({"activation": activation, "variant": variant, "mode": mode,
                                  "mse_mean": statistics.mean(row["values"][mode]["mse_std"] for row in part),
                                  "residual_mean": statistics.mean(row["values"][mode]["residual_mean"] for row in part),
                                  "residual_penalty_pct_mean": (statistics.mean(
                                      row["values"][mode]["residual_penalty_pct"] for row in part)
                                      if mode != "natural" else 0.0)})
    report = {
        "status": "LRKZ_V39_MATCHED_ARM_DESCRIPTOR_SHUFFLE_EVALUATED",
        "models": len(rows), "modes": MODES, "holdout_count": len(q),
        "rows": rows, "interactions": interactions, "summaries": summaries,
        "model_weights_and_projector_fixed_within_each_arm": True,
        "beta_natural_in_all_modes": True,
        "holdout_used_for_selection": False,
        "original_appendix_j_certified": False,
        "source_hashes": {"config": sha(config_path), "labels_summary": sha(labels_summary_path),
                          "targets": sha(targets_path), "training_protocol": sha(training_path),
                          "evaluator_code": sha(Path(__file__))},
        "claim_boundary": "Matched three-arm frozen pi-shuffle intervention on new IEEE solver inputs. Difference-in-differences tests physical versus generic controller sensitivity; does not retroactively certify submitted Appendix J."
    }
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "models": result["models"]}, indent=2))


if __name__ == "__main__":
    main()
