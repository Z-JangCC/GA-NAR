"""Evaluate frozen physical/random/quantile pi heads on new train-split targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from rebuttal.model import PaperFaithfulGANR
from rebuttal.run_lrkz_ieee_modulation_v36 import ACTIVATIONS, BUDGET


VARIANTS = ["physics_true", "projector_random", "random_quantile_matched"]


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rmse(prediction: np.ndarray, target: np.ndarray) -> float:
    return math.sqrt(float(np.mean((prediction - target) ** 2)))


def evaluate(root: Path, config_path: Path, output: Path) -> dict:
    config = json.loads(config_path.read_text())
    if (config["protocol_id"] != "LRKZ_IEEE_TRAIN_SPLIT_DISJOINT_GEOMETRY_PROBE_V42" or
            config["status"] != "LOCKED_BEFORE_V42_PROBE_TARGET_CONSTRUCTION" or
            config["variants"] != VARIANTS or config["activations"] != ACTIVATIONS or
            config["seeds"] != [0, 1, 2] or
            config["probe_targets_used_for_training_or_selection"] or
            config["test_or_validation_inputs_allowed"] or
            config["original_appendix_j_certified"]):
        raise ValueError("V42 descriptor evaluation protocol changed")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"V42 descriptor evaluation exists: {output}")
    probe_path = root / "rebuttal_runs/LRKZ_IEEE_DESCRIPTOR_PROBE_V42/targets.npz"
    probe_summary_path = probe_path.with_name("summary.json")
    probe_verification_path = root / "audits/lrkz_ieee_descriptor_probe_v42_verification.json"
    summary, verified = (json.loads(path.read_text()) for path in
                         (probe_summary_path, probe_verification_path))
    if (summary["status"] != "LRKZ_V42_DISJOINT_TRAIN_GEOMETRY_TARGETS_UNEVALUATED" or
            summary["source_hashes"]["targets"] != sha(probe_path) or
            verified["status"] != "PASS_LRKZ_V42_DISJOINT_TRAIN_GEOMETRY_PROBE" or
            verified["source_hashes"]["targets"] != sha(probe_path) or
            verified["test_or_validation_inputs_used"]):
        raise ValueError("V42 physical probe targets not verified")
    dataset_path = root / config["dataset"]
    with np.load(dataset_path, allow_pickle=False) as data:
        q_mean, q_scale, output_dim = data["q_mean"], data["q_scale"], data["z"].shape[1]
    with np.load(probe_path, allow_pickle=False) as bank:
        centers, indices = bank["centers"], bank["center_indices"]
        probe_physical, probe_random, probe_quantile = (bank[key] for key in
            ("pi_physical", "pi_random", "pi_quantile"))
        projectors = bank["projectors"]
    source_target_path = root / config["source_targets"]
    quantile_target_path = root / config["source_quantile_targets"]
    with np.load(source_target_path, allow_pickle=False) as source:
        train_physical, train_random = source["pi"][0], source["pi"][1:]
    with np.load(quantile_target_path, allow_pickle=False) as source:
        train_quantile = source["pi_matched"]
    x = torch.from_numpy(((centers - q_mean) / q_scale).astype(np.float32)).double()
    reference_root = root / config["source_physical_random_models"]
    quantile_root = root / config["source_quantile_random_models"]
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rows = []
    for activation in ACTIVATIONS:
        for variant in VARIANTS:
            for seed in (0, 1, 2):
                if variant == "physics_true":
                    target, train_target, projector = probe_physical, train_physical, projectors[0]
                    folder = reference_root / activation / variant / str(seed)
                    expected_status = "LRKZ_V36_IEEE_SCALE_POINT_ONE_ACTIVE_VALIDATION_ONLY"
                elif variant == "projector_random":
                    target, train_target, projector = (probe_random[seed], train_random[seed],
                                                       projectors[seed + 1])
                    folder = reference_root / activation / variant / str(seed)
                    expected_status = "LRKZ_V36_IEEE_SCALE_POINT_ONE_ACTIVE_VALIDATION_ONLY"
                else:
                    target, train_target, projector = (probe_quantile[seed], train_quantile[seed],
                                                       projectors[seed + 1])
                    folder = quantile_root / activation / str(seed)
                    expected_status = "LRKZ_V40_RANDOM_QUANTILE_MATCHED_ACTIVE_VALIDATION_ONLY"
                checkpoint_path = folder / "checkpoint.pt"
                metric_path = folder / "metrics.json"
                metric = json.loads(metric_path.read_text())
                if (metric["status"] != expected_status or
                        metric["source_hashes"]["checkpoint"] != sha(checkpoint_path) or
                        metric.get("test_used_for_training_or_selection",
                                   metric.get("test_used_for_selection_or_training", True))):
                    raise ValueError(f"V42 frozen controller invalid: {activation}/{variant}/{seed}")
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                model = PaperFaithfulGANR(x.shape[1], output_dim, projector, activation,
                                          adapter_scale=BUDGET["adapter_scale"])
                model.load_state_dict(payload["state_dict"], strict=True)
                model = model.double().eval()
                with torch.no_grad():
                    _, aux = model(x, return_aux=True)
                prediction = aux["pi"].numpy()
                baseline = np.broadcast_to(train_target.mean(axis=0), target.shape)
                error = rmse(prediction, target)
                baseline_error = rmse(baseline, target)
                if not np.isfinite(prediction).all() or baseline_error <= 0:
                    raise ValueError("V42 target or controller output invalid")
                out_folder = output / activation / variant / str(seed)
                out_folder.mkdir(parents=True)
                vectors_path = out_folder / "pi_predictions.npz"
                np.savez_compressed(vectors_path, center_indices=indices,
                                    pi_prediction=prediction, pi_target=target,
                                    pi_constant=baseline)
                rows.append({"activation": activation, "variant": variant, "seed": seed,
                             "pi_rmse": error, "constant_pi_rmse": baseline_error,
                             "pi_rmse_over_constant": error / baseline_error,
                             "predicted_pi_dominant_sd": float(prediction[:, 0].std(ddof=1)),
                             "target_pi_dominant_sd": float(target[:, 0].std(ddof=1)),
                             "checkpoint_sha256": sha(checkpoint_path),
                             "training_metrics_sha256": sha(metric_path),
                             "probe_targets_sha256": sha(probe_path),
                             "vectors_sha256": sha(vectors_path)})
                print(f"V42 {activation}/{variant}/{seed} target fit complete", flush=True)
    if len(rows) != 54:
        raise ValueError("V42 full controller coverage incomplete")
    lookup = {(row["activation"], row["variant"], row["seed"]): row for row in rows}
    paired = []
    for activation in ACTIVATIONS:
        for seed in (0, 1, 2):
            physical = lookup[(activation, "physics_true", seed)]
            for variant in VARIANTS[1:]:
                control = lookup[(activation, variant, seed)]
                paired.append({"activation": activation, "seed": seed, "comparator": variant,
                               "control_minus_physical_fit_ratio":
                               control["pi_rmse_over_constant"] - physical["pi_rmse_over_constant"]})
    by_variant = {}
    for variant in VARIANTS:
        part = [row for row in rows if row["variant"] == variant]
        by_variant[variant] = {"models": len(part),
                               "pi_rmse_over_constant_mean": statistics.mean(
                                   row["pi_rmse_over_constant"] for row in part),
                               "predicted_pi_sd_mean": statistics.mean(
                                   row["predicted_pi_dominant_sd"] for row in part),
                               "target_pi_sd_mean": statistics.mean(
                                   row["target_pi_dominant_sd"] for row in part)}
    result = {"status": "LRKZ_V42_FROZEN_CONTROLLER_DISJOINT_GEOMETRY_TARGETS_EVALUATED",
              "models": len(rows), "centers": len(indices), "variants": VARIANTS,
              "rows": rows, "paired": paired, "by_variant": by_variant,
              "supervised_train_inputs_but_geometry_targets_disjoint": True,
              "probe_targets_used_for_training_or_selection": False,
              "original_appendix_j_certified": False,
              "source_hashes": {"config": sha(config_path), "probe_summary": sha(probe_summary_path),
                                "probe_verification": sha(probe_verification_path),
                                "dataset": sha(dataset_path), "source_targets": sha(source_target_path),
                                "quantile_targets": sha(quantile_target_path),
                                "evaluation_code": sha(Path(__file__))},
              "claim_boundary": "Descriptor-head generalization to new geometry target IDs within the supervised train population. Not a disjoint supervised test-input result or an end-to-end predictor gain."
              }
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.root.resolve(), args.config.resolve(), args.out.resolve())
    print(json.dumps({"status": result["status"], "models": result["models"],
                      "by_variant": result["by_variant"]}, indent=2))


if __name__ == "__main__":
    main()
